"""Self-contained core modules for PrismaStereo-V3.2.

Key upgrades over V3.1 (preserving >90% tensor shape compatibility for V3.1 warm-start):
- OpticalFPNExtractorV32: taps existing 1/2-scale optical stem feature s2 at zero backbone cost
- SpecularGatedCostVolumeV32: chunk-vectorized pure-2D cost volume builder (8x fewer kernel launches)
- BoundaryAnchoredPlanarScanV3 (BGPS-v3): Border-Aware Homogeneous Affine-Intercept Parallel Prefix Scan
  that strictly blocks non-Lambertian image-border false anchors (solving Bedroom full-height mirrors)
- VectorizedMirrorProtectedSubpixelGRU (MP-GRU-v2): single-shot batched-offset tensor gather replacing
  108 Python offset loops (cutting Eager dispatch overhead dramatically)
- HalfScaleEdgeUpsampler: 2-stage 1/4 -> 1/2 -> 1/1 convex upsampler with mirror-protected 1/2-scale
  optical edge refinement for crisp Middlebury/ETH3D/Cat-0 boundaries
- Training-only MultiScaleDistillAdapters: projects 1/8, 1/16, 1/32 backbone features to frozen DPT/DINOv2
  space during training, and is completely deleted in switch_to_deploy() (0.000M deploy overhead)
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv2d(nn.Module):
    """Structurally re-parameterizable 3x3 + 1x1 + Identity conv block with lossless deploy fusion."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.groups = groups
        self.deploy = deploy
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

        if deploy:
            self.reparam_conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1, groups=groups, bias=True
            )
        else:
            self.branch_3x3 = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
            self.branch_1x1 = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, padding=0, groups=groups, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
            self.branch_id = (
                nn.BatchNorm2d(in_channels) if (out_channels == in_channels and stride == 1) else None
            )

    @staticmethod
    def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
        std = torch.sqrt(bn.running_var.double() + bn.eps)
        gamma = bn.weight.double()
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        return conv.weight.double() * scale, bn.bias.double() - bn.running_mean.double() * gamma / std

    def _fuse_identity_bn(self, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
        input_dim = self.in_channels // self.groups
        kernel = torch.zeros(
            (self.in_channels, input_dim, 3, 3), dtype=torch.float64, device=bn.weight.device
        )
        for i in range(self.in_channels):
            kernel[i, i % input_dim, 1, 1] = 1.0
        std = torch.sqrt(bn.running_var.double() + bn.eps)
        gamma = bn.weight.double()
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * scale, bn.bias.double() - bn.running_mean.double() * gamma / std

    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = self.branch_3x3[0].weight.dtype
        k3, b3 = self._fuse_conv_bn(self.branch_3x3[0], self.branch_3x3[1])
        k1, b1 = self._fuse_conv_bn(self.branch_1x1[0], self.branch_1x1[1])
        kernel = k3 + F.pad(k1, [1, 1, 1, 1])
        bias = b3 + b1
        if self.branch_id is not None:
            kid, bid = self._fuse_identity_bn(self.branch_id)
            kernel = kernel + kid
            bias = bias + bid
        return kernel.to(orig_dtype), bias.to(orig_dtype)

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.reparam_conv.weight.data.copy_(kernel)
        self.reparam_conv.bias.data.copy_(bias)
        delattr(self, "branch_3x3")
        delattr(self, "branch_1x1")
        if hasattr(self, "branch_id"):
            delattr(self, "branch_id")
        self.deploy = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam_conv(x))
        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.branch_id is not None:
            out = out + self.branch_id(x)
        return self.act(out)


class RepDSBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, deploy: bool = False) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        self.dw = RepConv2d(in_ch, in_ch, stride=stride, groups=in_ch, act=True, deploy=deploy)
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw(self.dw(x))
        return out + x if self.use_res else out


class DichromaticMonogenicStem(nn.Module):
    """DMP-Stem: Adaptive SUV Specular-Free Projection + Pure-2D Multi-Scale Riesz Local Phase."""

    def __init__(self) -> None:
        super().__init__()
        self.illum_net = nn.Sequential(nn.Linear(6, 16), nn.SiLU(inplace=True), nn.Linear(16, 3))
        nn.init.zeros_(self.illum_net[-1].weight)
        nn.init.zeros_(self.illum_net[-1].bias)
        self.register_buffer("neutral_white", torch.full((1, 3, 1, 1), 1.0 / math.sqrt(3.0)))

        self.spec_gain = nn.Parameter(torch.tensor(6.0))
        self.spec_thresh = nn.Parameter(torch.tensor(1.15))
        self.spec_chroma_weight = nn.Parameter(torch.tensor(1.2))

        even_k = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32
        ) / 4.0
        odd_x = torch.tensor(
            [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=torch.float32
        ) / 16.0
        odd_y = odd_x.t().contiguous()
        quad_bank = torch.stack([even_k, odd_x, odd_y], dim=0).unsqueeze(1)

        self.quad_s1 = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=False)
        self.quad_s2 = nn.Conv2d(1, 3, kernel_size=3, padding=2, dilation=2, bias=False)
        with torch.no_grad():
            self.quad_s1.weight.copy_(quad_bank)
            self.quad_s2.weight.copy_(quad_bank)

    def _compute_phase_features(self, luma: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
        resp = conv(luma)
        even, ox, oy = resp[:, 0:1], resp[:, 1:2], resp[:, 2:3]
        energy = torch.sqrt(even * even + ox * ox + oy * oy + 1e-4)
        return torch.cat([even / energy, ox / energy, oy / energy, torch.tanh(energy * 2.0)], dim=1)

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        avg_pool = img.mean(dim=(2, 3))
        max_pool = img.amax(dim=(2, 3))
        delta_e = 0.35 * torch.tanh(self.illum_net(torch.cat([avg_pool, max_pool], dim=1)))
        e_s = F.normalize(self.neutral_white.to(img.dtype) + delta_e.unsqueeze(-1).unsqueeze(-1), p=2, dim=1, eps=1e-6)

        i_par = (img * e_s).sum(dim=1, keepdim=True)
        i_perp = img - i_par * e_s
        chroma_norm = torch.sqrt((i_perp * i_perp).sum(dim=1, keepdim=True) + 1e-6)
        spec_mask = torch.sigmoid(self.spec_gain * (i_par - self.spec_thresh - self.spec_chroma_weight * chroma_norm))

        luma = img.mean(dim=1, keepdim=True)
        p1 = self._compute_phase_features(luma, self.quad_s1)
        p2 = self._compute_phase_features(luma, self.quad_s2)
        phase_all = torch.cat([p1, p2], dim=1)  # 8 channels
        return torch.cat([img, i_perp, spec_mask, phase_all], dim=1), spec_mask, phase_all


class OpticalFPNExtractorV32(nn.Module):
    """4-scale (1/4, 1/8, 1/16, 1/32) optical FPN that also exposes the 1/2-scale stem feature s2."""

    def __init__(
        self,
        stem_channels: int = 48,
        fpn_channels: Tuple[int, int, int, int] = (96, 144, 192, 240),
        deploy: bool = False,
    ) -> None:
        super().__init__()
        c4, c8, c16, c32 = fpn_channels
        self.dmp_stem = DichromaticMonogenicStem()
        # Keep exact sequential attribute name `stem` for 100% V3.1 warm-start compatibility
        self.stem = nn.Sequential(
            RepConv2d(15, stem_channels, stride=2, deploy=deploy),
            RepConv2d(stem_channels, c4, stride=2, deploy=deploy),
        )
        self.stage4 = nn.Sequential(RepDSBlock(c4, c4, deploy=deploy), RepDSBlock(c4, c4, deploy=deploy))
        self.stage8 = nn.Sequential(
            RepConv2d(c4, c8, stride=2, deploy=deploy),
            RepDSBlock(c8, c8, deploy=deploy),
            RepDSBlock(c8, c8, deploy=deploy),
        )
        self.stage16 = nn.Sequential(
            RepConv2d(c8, c16, stride=2, deploy=deploy),
            RepDSBlock(c16, c16, deploy=deploy),
            RepDSBlock(c16, c16, deploy=deploy),
        )
        self.stage32 = nn.Sequential(
            RepConv2d(c16, c32, stride=2, deploy=deploy),
            RepDSBlock(c32, c32, deploy=deploy),
            RepDSBlock(c32, c32, deploy=deploy),
        )

        self.lat32_to_16 = nn.Conv2d(c32, c16, kernel_size=1)
        self.fuse16 = RepDSBlock(c16, c16, deploy=deploy)
        self.lat16_to_8 = nn.Conv2d(c16, c8, kernel_size=1)
        self.fuse8 = RepDSBlock(c8, c8, deploy=deploy)
        self.lat8_to_4 = nn.Conv2d(c8, c4, kernel_size=1)
        self.fuse4 = RepDSBlock(c4, c4, deploy=deploy)

    def encode_pyramid(
        self, img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        opt_feats, spec_mask, phase_all = self.dmp_stem(img)
        s2 = self.stem[0](opt_feats)
        s4 = self.stage4(self.stem[1](s2))
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        s32 = self.stage32(s16)

        f16 = self.fuse16(s16 + F.interpolate(self.lat32_to_16(s32), size=s16.shape[-2:], mode="bilinear", align_corners=False))
        f8 = self.fuse8(s8 + F.interpolate(self.lat16_to_8(f16), size=s8.shape[-2:], mode="bilinear", align_corners=False))
        return s2, s4, f8, f16, s32, spec_mask, phase_all

    def fuse_to_quarter(self, s4: torch.Tensor, f8: torch.Tensor) -> torch.Tensor:
        return self.fuse4(s4 + F.interpolate(self.lat8_to_4(f8), size=s4.shape[-2:], mode="bilinear", align_corners=False))


class MultiScaleDistillAdapters(nn.Module):
    """Training-only 1x1 projections mapping 1/8, 1/16, 1/32 student features to frozen DPT/DINOv2 teacher space.

    Deleted inside switch_to_deploy() -> strictly ZERO deploy parameters and ZERO deploy FLOPs.
    """

    def __init__(self, c8: int, c16: int, c32: int, dpt_dim: int = 64, dino_dim: int = 384) -> None:
        super().__init__()
        self.proj_f8 = nn.Conv2d(c8, dpt_dim, kernel_size=1, bias=True)
        self.proj_f16 = nn.Conv2d(c16, dpt_dim, kernel_size=1, bias=True)
        self.proj_f32_dino = nn.Conv2d(c32, dino_dim, kernel_size=1, bias=True)

    def forward(
        self, fl8: torch.Tensor, fl16: torch.Tensor, fl32: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        return {
            "distill_f8": self.proj_f8(fl8),
            "distill_f16": self.proj_f16(fl16),
            "distill_f32": self.proj_f32_dino(fl32),
        }


class CrossViewEpipolarPhaseAttention(nn.Module):
    """CEPA: 1D Horizontal Epipolar Cross-View Attention at 1/8 scale with Phase Bias & Specular Masking."""

    def __init__(self, channels: int, num_heads: int = 4, max_disp_eighth: int = 24) -> None:
        super().__init__()
        assert channels % num_heads == 0
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.max_disp_eighth = max_disp_eighth

        self.norm_l = nn.GroupNorm(8, channels)
        self.norm_r = nn.GroupNorm(8, channels)
        self.q_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        self.phase_bias_scale = nn.Parameter(torch.tensor(0.5))
        self.spec_penalty = nn.Parameter(torch.tensor(1.5))
        self.res_scale = nn.Parameter(torch.tensor(0.2))

    def forward(
        self,
        fl8: torch.Tensor,
        fr8: torch.Tensor,
        phase_l_8: torch.Tensor,
        phase_r_8: torch.Tensor,
        spec_r_8: torch.Tensor,
    ) -> torch.Tensor:
        b, c, h, w = fl8.shape
        nh, hd = self.num_heads, self.head_dim

        nl = self.norm_l(fl8)
        nr = self.norm_r(fr8)
        q = self.q_proj(nl).view(b, nh, hd, h, w).permute(0, 3, 1, 4, 2)  # (B, H, nH, W, hd)
        k = self.k_proj(nr).view(b, nh, hd, h, w).permute(0, 3, 1, 4, 2)
        v = self.v_proj(nr).view(b, nh, hd, h, w).permute(0, 3, 1, 4, 2)

        attn_logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(float(hd))

        pl = F.normalize(phase_l_8.float(), p=2, dim=1, eps=1e-6).permute(0, 2, 3, 1)
        pr = F.normalize(phase_r_8.float(), p=2, dim=1, eps=1e-6).permute(0, 2, 3, 1)
        phase_sim = torch.matmul(pl, pr.transpose(-1, -2)).unsqueeze(2)
        attn_logits = attn_logits + self.phase_bias_scale.float() * phase_sim

        sr_pen = spec_r_8.float().permute(0, 2, 1, 3).unsqueeze(-2)
        attn_logits = attn_logits - F.softplus(self.spec_penalty.float()) * sr_pen

        idx = torch.arange(w, device=fl8.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        valid_epi = (diff >= -1) & (diff <= self.max_disp_eighth)
        attn_logits = attn_logits.masked_fill(~valid_epi.view(1, 1, 1, w, w), -1e4)

        attn = F.softmax(attn_logits, dim=-1).to(v.dtype)
        out = torch.matmul(attn, v)
        out = out.permute(0, 2, 4, 1, 3).contiguous().view(b, c, h, w)
        return fl8 + self.res_scale * self.out_proj(out)


class SpecularGatedCostVolumeV32(nn.Module):
    """Chunk-vectorized Specular-Gated Cost Volume (exact numerical match to V3.1, 8x fewer Python launches)."""

    def __init__(
        self,
        feat_channels: int,
        max_disp_quarter: int,
        groups: int = 8,
        chunk_size: int = 6,
    ) -> None:
        super().__init__()
        self.max_disp_quarter = max_disp_quarter
        self.groups = groups
        self.chunk_size = max(1, chunk_size)
        self.app_proj = nn.Conv2d(feat_channels, feat_channels, kernel_size=1, bias=False)
        self.phase_proj = nn.Conv2d(feat_channels, feat_channels // 2, kernel_size=1, bias=False)
        self.group_weights = nn.Parameter(torch.ones(1, groups, 1, 1) / float(groups))
        self.spec_suppress = nn.Parameter(torch.tensor(0.6))
        self.phase_weight = nn.Parameter(torch.tensor(0.5))

    def forward(
        self, feat_l: torch.Tensor, feat_r: torch.Tensor, spec_l_q: torch.Tensor, spec_r_q: torch.Tensor
    ) -> torch.Tensor:
        b, c, h, w = feat_l.shape
        g = self.groups
        cg = c // g
        d_max = self.max_disp_quarter

        al = F.normalize(self.app_proj(feat_l).view(b, g, cg, h, w), p=2, dim=2, eps=1e-6)
        ar = F.normalize(self.app_proj(feat_r).view(b, g, cg, h, w), p=2, dim=2, eps=1e-6)
        pl = F.normalize(self.phase_proj(feat_l), p=2, dim=1, eps=1e-6)
        pr = F.normalize(self.phase_proj(feat_r), p=2, dim=1, eps=1e-6)

        gw = F.softmax(self.group_weights, dim=1).view(1, g, 1, 1, 1)
        lam_s = torch.sigmoid(self.spec_suppress)
        lam_p = F.softplus(self.phase_weight)

        # Left-pad right tensors by (d_max - 1): slice [d_max - 1 - d : d_max - 1 - d + w] aligns disparity d
        pad_l = d_max - 1
        ar_pad = F.pad(ar, (pad_l, 0), mode="constant", value=0.0)
        pr_pad = F.pad(pr, (pad_l, 0), mode="constant", value=0.0)
        sr_pad = F.pad(spec_r_q, (pad_l, 0), mode="constant", value=1.0)

        al_e = al.unsqueeze(-2)  # (B, G, CG, H, 1, W)
        pl_e = pl.unsqueeze(-2)  # (B, C/2, H, 1, W)
        sl_e = spec_l_q.unsqueeze(-2)  # (B, 1, H, 1, W)

        chunks: List[torch.Tensor] = []
        step = self.chunk_size
        for d0 in range(0, d_max, step):
            d1 = min(d0 + step, d_max)
            # Slice covers disparities [d0, d1 - 1]; unfold yields ascending start idx -> flip gives d = d0..d1-1
            start = d_max - d1
            end = d_max - 1 - d0 + w
            ar_win = ar_pad[..., start:end].unfold(-1, w, 1).flip(-2)  # (B, G, CG, H, K, W)
            pr_win = pr_pad[..., start:end].unfold(-1, w, 1).flip(-2)  # (B, C/2, H, K, W)
            sr_win = sr_pad[..., start:end].unfold(-1, w, 1).flip(-2)  # (B, 1, H, K, W)

            app_sim = ((al_e * ar_win).sum(dim=2) * gw).sum(dim=1)  # (B, H, K, W)
            ph_sim = (pl_e * pr_win).sum(dim=1)  # (B, H, K, W)
            spec_diff = torch.maximum(sl_e, sr_win).squeeze(1)  # (B, H, K, W)

            cost_chunk = ((1.0 - lam_s * spec_diff) * app_sim + lam_p * ph_sim).transpose(1, 2)  # (B, K, H, W)
            chunks.append(cost_chunk)

        return torch.cat(chunks, dim=1)


class MultiScaleStripExcitation(nn.Module):
    """MSCA: LightStereo-inspired Multi-Scale Depthwise Strip Attention for crisp ordinary & indoor aggregation."""

    def __init__(self, feat_ch: int, cost_ch: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(feat_ch, cost_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(cost_ch),
            nn.SiLU(inplace=True),
        )
        self.strip7_h = nn.Conv2d(cost_ch, cost_ch, kernel_size=(1, 7), padding=(0, 3), groups=cost_ch, bias=False)
        self.strip7_v = nn.Conv2d(cost_ch, cost_ch, kernel_size=(7, 1), padding=(3, 0), groups=cost_ch, bias=False)
        self.strip11_h = nn.Conv2d(cost_ch, cost_ch, kernel_size=(1, 11), padding=(0, 5), groups=cost_ch, bias=False)
        self.strip11_v = nn.Conv2d(cost_ch, cost_ch, kernel_size=(11, 1), padding=(5, 0), groups=cost_ch, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(cost_ch, cost_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, cost: torch.Tensor, feat_l: torch.Tensor) -> torch.Tensor:
        f = self.proj(feat_l)
        ctx = f + self.strip7_v(self.strip7_h(f)) + self.strip11_v(self.strip11_h(f))
        return cost * (0.5 + self.gate(ctx))


class ChannelBoosted2DAggregatorV31(nn.Module):
    """Pure-2D U-Net cost aggregator with MSCA strip excitation returning both cost logits & 1/4 context."""

    def __init__(
        self,
        max_disp_quarter: int,
        fpn_channels: Tuple[int, int, int],
        agg_channels: Tuple[int, int, int],
        deploy: bool = False,
    ) -> None:
        super().__init__()
        c4, c8, c16 = fpn_channels
        a4, a8, a16 = agg_channels
        self.in_proj = RepConv2d(max_disp_quarter, a4, stride=1, deploy=deploy)
        self.excite4 = MultiScaleStripExcitation(c4, a4)
        self.enc4 = nn.Sequential(RepDSBlock(a4, a4, deploy=deploy), RepDSBlock(a4, a4, deploy=deploy))

        self.down8 = RepConv2d(a4, a8, stride=2, deploy=deploy)
        self.excite8 = MultiScaleStripExcitation(c8, a8)
        self.enc8 = nn.Sequential(RepDSBlock(a8, a8, deploy=deploy), RepDSBlock(a8, a8, deploy=deploy))

        self.down16 = RepConv2d(a8, a16, stride=2, deploy=deploy)
        self.excite16 = MultiScaleStripExcitation(c16, a16)
        self.bottleneck = nn.Sequential(RepDSBlock(a16, a16, deploy=deploy), RepDSBlock(a16, a16, deploy=deploy))

        self.up8 = nn.Sequential(
            nn.Conv2d(a16 + a8, a8, kernel_size=1, bias=False),
            nn.BatchNorm2d(a8),
            nn.SiLU(inplace=True),
            RepDSBlock(a8, a8, deploy=deploy),
        )
        self.up4 = nn.Sequential(
            nn.Conv2d(a8 + a4, a4, kernel_size=1, bias=False),
            nn.BatchNorm2d(a4),
            nn.SiLU(inplace=True),
            RepDSBlock(a4, a4, deploy=deploy),
        )
        self.out_head = nn.Conv2d(a4, max_disp_quarter, kernel_size=3, padding=1)

    def forward(
        self, cost: torch.Tensor, f4: torch.Tensor, f8: torch.Tensor, f16: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x4 = self.enc4(self.excite4(self.in_proj(cost), f4))
        x8 = self.enc8(self.excite8(self.down8(x4), f8))
        x16 = self.bottleneck(self.excite16(self.down16(x8), f16))

        u8 = F.interpolate(x16, size=x8.shape[-2:], mode="bilinear", align_corners=False)
        u8 = self.up8(torch.cat([u8, x8], dim=1))
        u4 = F.interpolate(u8, size=x4.shape[-2:], mode="bilinear", align_corners=False)
        u4 = self.up4(torch.cat([u4, x4], dim=1))
        return self.out_head(u4), u4


class DualModeRayTransmittanceHead(nn.Module):
    """Dual-Mode RTD-Head: Unbiased Soft-Argmin for ordinary scenes + Beer-Lambert dual-layer for glass."""

    def __init__(self, max_disp_quarter: int, extinction_gamma: float = 3.0) -> None:
        super().__init__()
        self.max_disp_quarter = max_disp_quarter
        self.extinction_gamma = extinction_gamma
        self.opacity_bias = nn.Parameter(torch.tensor(-1.5))
        disp_asc = torch.arange(0, max_disp_quarter, dtype=torch.float32).view(1, -1, 1, 1)
        disp_nf = torch.arange(max_disp_quarter - 1, -1, -1, dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("disp_asc", disp_asc, persistent=False)
        self.register_buffer("disp_near_to_far", disp_nf, persistent=False)

    def forward(self, cost_logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        orig_dtype = cost_logits.dtype
        logits_f = cost_logits.float()

        cost_prob = F.softmax(logits_f, dim=1)
        disp_soft = (cost_prob * self.disp_asc.float()).sum(dim=1, keepdim=True)

        logits_nf = torch.flip(logits_f, dims=[1])
        alpha = torch.sigmoid(logits_nf + self.opacity_bias.float())

        log_surv = torch.log((1.0 - alpha).clamp(min=1e-5, max=1.0))
        cum_log_surv = torch.cumsum(log_surv, dim=1)
        excl_log_t = F.pad(cum_log_surv[:, :-1], (0, 0, 0, 0, 1, 0), mode="constant", value=0.0)
        trans = torch.exp(excl_log_t)

        w_ray = trans * alpha
        w_ray_sum = w_ray.sum(dim=1, keepdim=True) + 1e-6

        trans_gamma = torch.exp(excl_log_t * self.extinction_gamma)
        w_fg = trans_gamma * alpha
        d_grid = self.disp_near_to_far.float()
        disp_beer_fg = (w_fg * d_grid).sum(dim=1, keepdim=True) / (w_fg.sum(dim=1, keepdim=True) + 1e-6)

        w_bg = (1.0 - trans_gamma) * w_ray
        w_bg_sum = w_bg.sum(dim=1, keepdim=True)
        transparency = (w_bg_sum / w_ray_sum).clamp(0.0, 1.0)
        disp_bg_raw = (w_bg * d_grid).sum(dim=1, keepdim=True) / (w_bg_sum + 1e-6)
        disp_bg = torch.minimum(transparency * disp_bg_raw + (1.0 - transparency) * disp_beer_fg, disp_beer_fg)

        entropy = -(cost_prob * torch.log(cost_prob.clamp(min=1e-6))).sum(dim=1, keepdim=True)
        stereo_uncertainty = (entropy / math.log(float(self.max_disp_quarter))).clamp(0.0, 1.0)

        return {
            "disp_soft_quarter": disp_soft.to(orig_dtype),
            "disp_beer_fg_quarter": disp_beer_fg.to(orig_dtype),
            "disp_bg_quarter": disp_bg.to(orig_dtype),
            "transparency_quarter": transparency.to(orig_dtype),
            "stereo_uncertainty_quarter": stereo_uncertainty.to(orig_dtype),
            "cost_prob_quarter": cost_prob.to(orig_dtype),
        }


class AsymmetricMonocularNormalHeadV31(nn.Module):
    """Left-view structural, normal, material (ToM), & supervised discontinuity-edge branch with 1/32 context."""

    def __init__(self, c8: int, c16: int, c32: int, hidden: int = 144, deploy: bool = False) -> None:
        super().__init__()
        h2 = hidden // 2
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c32, h2, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.mid_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(c32, h2, kernel_size=1, bias=False),
            nn.BatchNorm2d(h2),
            nn.SiLU(inplace=True),
        )
        self.proj32 = nn.Conv2d(c32, h2, kernel_size=1, bias=False)
        self.proj16 = nn.Conv2d(c16, h2, kernel_size=1, bias=False)
        self.proj8 = nn.Conv2d(c8, h2, kernel_size=1, bias=False)

        self.trunk = nn.Sequential(
            RepConv2d(h2 * 5, hidden, stride=1, deploy=deploy),
            RepDSBlock(hidden, hidden, deploy=deploy),
            RepDSBlock(hidden, hidden, deploy=deploy),
        )
        self.normal_head = nn.Conv2d(hidden, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.normal_head.weight)
        with torch.no_grad():
            self.normal_head.bias.copy_(torch.tensor([0.0, 0.0, 1.0]))

        self.mono_disp_head = nn.Sequential(
            nn.Conv2d(hidden, h2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(h2),
            nn.SiLU(inplace=True),
            nn.Conv2d(h2, 1, kernel_size=1),
        )
        # 4 material classes: [0: Lambertian, 1: Specular, 2: Transparent, 3: Mirror]
        self.tom_head = nn.Conv2d(hidden, 4, kernel_size=3, padding=1)
        with torch.no_grad():
            self.tom_head.bias.copy_(torch.tensor([1.0, -0.5, -0.5, -0.5]))

        self.edge_head = nn.Conv2d(hidden, 1, kernel_size=3, padding=1)

    def forward(self, fl8: torch.Tensor, fl16: torch.Tensor, fl32: torch.Tensor) -> Dict[str, torch.Tensor]:
        h8, w8 = fl8.shape[-2:]
        g1 = self.global_pool(fl32).expand(-1, -1, h8, w8)
        g4 = F.interpolate(self.mid_pool(fl32), size=(h8, w8), mode="bilinear", align_corners=False)
        p32 = F.interpolate(self.proj32(fl32), size=(h8, w8), mode="bilinear", align_corners=False)
        p16 = F.interpolate(self.proj16(fl16), size=(h8, w8), mode="bilinear", align_corners=False)
        p8 = self.proj8(fl8)

        feat = self.trunk(torch.cat([p8, p16, p32, g4, g1], dim=1))
        normal = F.normalize(self.normal_head(feat), p=2, dim=1, eps=1e-6)
        mono_disp_rel = F.softplus(self.mono_disp_head(feat)) + 1e-3

        tom_logits = self.tom_head(feat)
        tom_probs = F.softmax(tom_logits.float(), dim=1).to(feat.dtype)
        p_tom = (1.0 - tom_probs[:, 0:1]).clamp(0.0, 1.0)
        p_trans = tom_probs[:, 2:3].clamp(0.0, 1.0)
        p_mirror = tom_probs[:, 3:4].clamp(0.0, 1.0)

        edge_logits = self.edge_head(feat)
        edge_prob = torch.sigmoid(edge_logits)

        return {
            "surface_normal": normal,
            "mono_disp_rel": mono_disp_rel,
            "tom_logits": tom_logits,
            "p_tom": p_tom,
            "p_trans": p_trans,
            "p_mirror": p_mirror,
            "edge_logits": edge_logits,
            "edge_prob": edge_prob,
            "mono_feat": feat,
        }


class TileGridWLSAlign(nn.Module):
    """4x4 Spatial Tile + Global Fallback Centered Ridge-Regularized WLS Monocular-to-Stereo Alignment."""

    def __init__(self, ridge_s: float = 1e-2, ridge_t: float = 1e-2, grid_size: int = 4) -> None:
        super().__init__()
        self.ridge_s = ridge_s
        self.ridge_t = ridge_t
        self.grid_size = grid_size

    def forward(
        self,
        mono_rel: torch.Tensor,
        stereo_disp: torch.Tensor,
        anchor_weight: torch.Tensor,
        max_disp_scale: float,
    ) -> torch.Tensor:
        orig_dtype = mono_rel.dtype
        b, _, h, w = mono_rel.shape
        x = mono_rel.float()
        y = stereo_disp.float()
        wt = anchor_weight.float().clamp(min=1e-4)

        w_flat = wt.view(b, -1)
        w_norm = w_flat / (w_flat.sum(dim=1, keepdim=True) + 1e-6)
        x_flat = x.view(b, -1)
        y_flat = y.view(b, -1)

        mx_g = (w_norm * x_flat).sum(dim=1, keepdim=True)
        my_g = (w_norm * y_flat).sum(dim=1, keepdim=True)
        dx_g = x_flat - mx_g
        dy_g = y_flat - my_g
        var_g = (w_norm * dx_g * dx_g).sum(dim=1, keepdim=True)
        cov_g = (w_norm * dx_g * dy_g).sum(dim=1, keepdim=True)
        scale_g = ((cov_g + self.ridge_s) / (var_g + self.ridge_s + 1e-6)).clamp(0.05, 20.0)
        aligned_g = (my_g + scale_g * dx_g).view(b, 1, h, w)

        g = (self.grid_size, self.grid_size)
        w_tile = F.adaptive_avg_pool2d(wt, g)
        w_tile_safe = w_tile + 1e-5
        mx_tile = F.adaptive_avg_pool2d(wt * x, g) / w_tile_safe
        my_tile = F.adaptive_avg_pool2d(wt * y, g) / w_tile_safe

        mx_loc = F.interpolate(mx_tile, size=(h, w), mode="bilinear", align_corners=False)
        my_loc = F.interpolate(my_tile, size=(h, w), mode="bilinear", align_corners=False)
        dx_loc = x - mx_loc
        dy_loc = y - my_loc

        var_tile = F.adaptive_avg_pool2d(wt * dx_loc * dx_loc, g) / w_tile_safe
        cov_tile = F.adaptive_avg_pool2d(wt * dx_loc * dy_loc, g) / w_tile_safe
        scale_tile = ((cov_tile + self.ridge_s) / (var_tile + self.ridge_s + 1e-6)).clamp(0.05, 20.0)
        scale_loc = F.interpolate(scale_tile, size=(h, w), mode="bilinear", align_corners=False)
        aligned_loc = my_loc + scale_loc * dx_loc

        tile_conf = F.interpolate(w_tile / (w_tile + 0.08), size=(h, w), mode="bilinear", align_corners=False)
        aligned = tile_conf * aligned_loc + (1.0 - tile_conf) * aligned_g
        return F.relu(aligned).clamp(0.0, max_disp_scale).to(orig_dtype)


def parallel_associative_scan_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele parallel associative prefix scan for y_t = a_t * y_{t-1} + b_t along dim=-1."""
    length = b.shape[-1]
    if length <= 1:
        return b

    cur_a = a
    cur_b = b
    stride = 1
    while stride < length:
        new_b_tail = cur_a[..., stride:] * cur_b[..., :-stride] + cur_b[..., stride:]
        new_a_tail = cur_a[..., stride:] * cur_a[..., :-stride]
        cur_b = torch.cat([cur_b[..., :stride], new_b_tail], dim=-1)
        cur_a = torch.cat([cur_a[..., :stride], new_a_tail], dim=-1)
        stride <<= 1
    return cur_b


class BoundaryAnchoredPlanarScanV3(nn.Module):
    """BGPS-v3: Border-Aware Homogeneous Affine-Intercept Parallel Prefix Planar Scan.

    Fixes V3.1's t=0 border fake-anchor bug on full-height mirrors (e.g. Booster Bedroom):
    1. Only genuine interior Lambertian pixels (p_tom < thresh) can inject anchor mass w_inj.
       At the image border t=0, mirror/ToM pixels inject strictly ~0 weight instead of 1.0.
    2. Propagates exact 3D tilted planes via 3 homogeneous parallel prefix scans (W, B, M):
         W_t = r_t * W_{t-1} + w_inj_t
         B_t = r_t * B_{t-1} + w_inj_t * (d_t - u_t * s_tilde_t)
         M_t = r_t * M_{t-1} + w_inj_t * s_tilde_t
         d_hat_t = (B_t + u_t * M_t) / (W_t + eps)
    3. 4-way directional fusion uses log-reachability softmax so broken border-touching vertical
       directions (W ~= 0) automatically receive 0.000% weight while left/right frames carry 100%.
    """

    def __init__(self, max_disp_eighth: float, ref_scan_len: float = 64.0) -> None:
        super().__init__()
        self.max_disp_eighth = max_disp_eighth
        self.ref_scan_len = ref_scan_len
        self.slope_scale = nn.Parameter(torch.tensor(0.35))
        self.reach_temp = nn.Parameter(torch.tensor(0.35))
        self.gate_sharpness = nn.Parameter(torch.tensor(2.5))
        self.gate_thresh = nn.Parameter(torch.tensor(0.35))

        # Keep exact 6-channel input layout for V3.1 warm-start compatibility
        self.prior_gate = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 2, kernel_size=1),
        )
        self.replace_gate = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, kernel_size=1),
        )

    def _scan_direction_homogeneous(
        self,
        disp_obs: torch.Tensor,
        norm_slope: torch.Tensor,
        gate: torch.Tensor,
        lam_prob: torch.Tensor,
        edge_prob: torch.Tensor,
        anchor_w: torch.Tensor,
        axis: int,
        reverse: bool,
        reach_decay: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_d = disp_obs.float()
        x_sn = norm_slope.float()
        x_g = gate.float()
        x_lam = lam_prob.float()
        x_edge = edge_prob.float()
        x_w = anchor_w.float()

        if axis == -2:
            x_d = x_d.transpose(-1, -2)
            x_sn = x_sn.transpose(-1, -2)
            x_g = x_g.transpose(-1, -2)
            x_lam = x_lam.transpose(-1, -2)
            x_edge = x_edge.transpose(-1, -2)
            x_w = x_w.transpose(-1, -2)
        if reverse:
            x_d = torch.flip(x_d, dims=[-1])
            x_sn = -torch.flip(x_sn, dims=[-1])
            x_g = torch.flip(x_g, dims=[-1])
            x_lam = torch.flip(x_lam, dims=[-1])
            x_edge = torch.flip(x_edge, dims=[-1])
            x_w = torch.flip(x_w, dims=[-1])

        length = x_d.shape[-1]
        # Direction-aligned behind-anchor finite difference: compares pixel t with t-1 (the solid wall behind
        # the anchor, NEVER across the mirror interior ahead!) and suppresses depth-discontinuity spikes.
        step_diff = F.pad(x_d[..., 1:] - x_d[..., :-1], (1, 0), mode="constant", value=0.0)
        both_lam = F.pad(x_lam[..., 1:] * x_lam[..., :-1], (1, 0), mode="constant", value=0.0)
        smooth_mask = both_lam * (1.0 - x_edge).clamp(0.0, 1.0) * (step_diff.abs() < 2.0).float()
        x_s = smooth_mask * step_diff.clamp(-2.0, 2.0) + (1.0 - smooth_mask) * x_sn.clamp(-2.0, 2.0)

        # Normalized coordinate u in [0, 1] keeps affine intercept B_t well-conditioned for arbitrary L
        span = float(max(length - 1, 1))
        u = torch.linspace(0.0, 1.0, steps=length, device=x_d.device, dtype=torch.float32).view(1, 1, 1, length)
        s_tilde = x_s * span

        # Retention factor a_t (a_0 = 0 since no t=-1 exists)
        a = torch.cat([torch.zeros_like(x_g[..., :1]), x_g[..., 1:]], dim=-1)
        r = reach_decay * a

        # Border-aware anchor injection:
        # - Strictly require genuine Lambertian pixel (x_lam = 1 - sharp_tom) everywhere.
        # - At image boundary t=0, suppress injection by x_lam^2 * 0.25 so border-touching mirrors
        #   inject ~0 anchor weight instead of false virtual disparity.
        valid_lam_w = x_lam * x_w
        w_inj_interior = (1.0 - a[..., 1:]) * valid_lam_w[..., 1:]
        w_inj_border = (x_lam[..., :1] * x_lam[..., :1]) * valid_lam_w[..., :1] * 0.25
        w_inj = torch.cat([w_inj_border, w_inj_interior], dim=-1)

        # Exact homogeneous parallel prefix scans for tilted 3D plane extrapolation
        w_acc = parallel_associative_scan_1d(r, w_inj)
        b_acc = parallel_associative_scan_1d(r, w_inj * (x_d - u * s_tilde))
        m_acc = parallel_associative_scan_1d(r, w_inj * s_tilde)

        d_hat = ((b_acc + u * m_acc) / (w_acc + 1e-4)).clamp(0.0, self.max_disp_eighth)

        if reverse:
            d_hat = torch.flip(d_hat, dims=[-1])
            w_acc = torch.flip(w_acc, dims=[-1])
        if axis == -2:
            d_hat = d_hat.transpose(-1, -2)
            w_acc = w_acc.transpose(-1, -2)
        return d_hat, w_acc

    def forward(
        self,
        disp_fg_8: torch.Tensor,
        disp_mono_aligned: torch.Tensor,
        normal_8: torch.Tensor,
        p_tom: torch.Tensor,
        edge_prob: torch.Tensor,
        stereo_unc_8: torch.Tensor,
        spec_8: torch.Tensor,
        anchor_w: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        orig_dtype = disp_fg_8.dtype
        h8, w8 = disp_fg_8.shape[-2:]
        scale_exp = self.ref_scan_len / float(max(h8, w8))
        # Ultra-high mirror penetration: 0.996^60 ~= 0.786 across 480+ px wide mirrors
        max_retain = 0.996 ** scale_exp
        reach_decay = 0.990 ** scale_exp

        k_sharp = F.softplus(self.gate_sharpness.float()) + 5.0
        thresh = self.gate_thresh.float().clamp(0.18, 0.55)
        sharp_tom = torch.sigmoid(k_sharp * (p_tom.float() - thresh))
        lam_prob = (1.0 - sharp_tom).clamp(0.0, 1.0)
        edge_block = (1.0 - edge_prob.float()).clamp(0.0, 1.0) ** 2
        gate = (max_retain * sharp_tom * edge_block).clamp(0.0, max_retain)

        # Monocular normal-implied slopes (fallback when behind-anchor finite diff crosses a discontinuity)
        d_f = disp_fg_8.float()
        n_f = normal_8.float()
        nz_safe = n_f[:, 2:3].abs() + 0.35
        dx_norm = -self.slope_scale.float() * (n_f[:, 0:1] / nz_safe)
        dy_norm = -self.slope_scale.float() * (n_f[:, 1:2] / nz_safe)

        d_lr, w_lr = self._scan_direction_homogeneous(
            d_f, dx_norm, gate, lam_prob, edge_prob, anchor_w, axis=-1, reverse=False, reach_decay=reach_decay
        )
        d_rl, w_rl = self._scan_direction_homogeneous(
            d_f, dx_norm, gate, lam_prob, edge_prob, anchor_w, axis=-1, reverse=True, reach_decay=reach_decay
        )
        d_tb, w_tb = self._scan_direction_homogeneous(
            d_f, dy_norm, gate, lam_prob, edge_prob, anchor_w, axis=-2, reverse=False, reach_decay=reach_decay
        )
        d_bt, w_bt = self._scan_direction_homogeneous(
            d_f, dy_norm, gate, lam_prob, edge_prob, anchor_w, axis=-2, reverse=True, reach_decay=reach_decay
        )

        # Log-reachability 4-way fusion: border-corrupted directions with W ~= 0 get strictly ~0% weight
        w_stack = torch.cat([w_lr, w_rl, w_tb, w_bt], dim=1)  # (B, 4, H, W)
        d_stack = torch.cat([d_lr, d_rl, d_tb, d_bt], dim=1)
        temp = F.softplus(self.reach_temp.float()) + 0.15
        log_w = torch.log(w_stack.clamp(min=1e-6))
        dir_weights = F.softmax(log_w / temp, dim=1)

        total_reach = w_stack.sum(dim=1, keepdim=True)
        scan_conf = (total_reach / (total_reach + 0.05)).clamp(0.0, 1.0)
        d_scan_raw = (dir_weights * d_stack).sum(dim=1, keepdim=True)
        # If NO direction reached a valid Lambertian frame (e.g. 100% zoomed-in mirror), fall back to mono
        disp_scan = (
            scan_conf * d_scan_raw + (1.0 - scan_conf) * disp_mono_aligned.float()
        ).clamp(0.0, self.max_disp_eighth).to(orig_dtype)
        scan_conf_t = scan_conf.to(orig_dtype)

        gate_in = torch.cat(
            [
                p_tom,
                edge_prob,
                stereo_unc_8,
                spec_8,
                scan_conf_t,
                (disp_scan - disp_fg_8).abs() / (self.max_disp_eighth + 1e-6),
            ],
            dim=1,
        )
        prior_w = F.softmax(self.prior_gate(gate_in).float(), dim=1).to(orig_dtype)
        disp_nonlam = prior_w[:, 0:1] * disp_scan + prior_w[:, 1:2] * disp_mono_aligned

        # Lambertian protection: when p_tom ~= 0 (ordinary scenes), replace_alpha -> 0 cleanly
        replace_alpha = (p_tom * torch.sigmoid(self.replace_gate(gate_in))).clamp(0.0, 1.0)
        disp_planar = ((1.0 - replace_alpha) * disp_fg_8 + replace_alpha * disp_nonlam).clamp(
            0.0, self.max_disp_eighth
        )

        return {
            "disp_planar_8": disp_planar,
            "disp_scan_8": disp_scan,
            "replace_alpha_8": replace_alpha,
            "mean_reach_8": scan_conf_t,
            "prior_weights": prior_w,
        }


class AxialConvGRUCell(nn.Module):
    """Lightweight separable axial (1x5 horizontal + 5x1 vertical) ConvGRU cell for 1/4-scale refinement."""

    def __init__(self, hidden_dim: int, input_dim: int) -> None:
        super().__init__()
        in_ch = hidden_dim + input_dim
        self.convz_h = nn.Conv2d(in_ch, hidden_dim, kernel_size=(1, 5), padding=(0, 2))
        self.convr_h = nn.Conv2d(in_ch, hidden_dim, kernel_size=(1, 5), padding=(0, 2))
        self.convq_h = nn.Conv2d(in_ch, hidden_dim, kernel_size=(1, 5), padding=(0, 2))

        self.convz_v = nn.Conv2d(in_ch, hidden_dim, kernel_size=(5, 1), padding=(2, 0))
        self.convr_v = nn.Conv2d(in_ch, hidden_dim, kernel_size=(5, 1), padding=(2, 0))
        self.convq_v = nn.Conv2d(in_ch, hidden_dim, kernel_size=(5, 1), padding=(2, 0))

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz_h(hx))
        r = torch.sigmoid(self.convr_h(hx))
        q = torch.tanh(self.convq_h(torch.cat([r * h, x], dim=1)))
        h = (1.0 - z) * h + z * q

        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz_v(hx))
        r = torch.sigmoid(self.convr_v(hx))
        q = torch.tanh(self.convq_v(torch.cat([r * h, x], dim=1)))
        return (1.0 - z) * h + z * q


class VectorizedMirrorProtectedSubpixelGRU(nn.Module):
    """MP-GRU-v2: Single-shot vectorized 9-offset correlation & 2-level cost lookup with mirror shield.

    Preserves 100% parameter name/shape compatibility with V3.1's MirrorProtectedSubpixelGRU for warm-start,
    while eliminating all 108 Python `for dz` gather loops to drastically accelerate Eager inference & training.
    """

    def __init__(
        self,
        feat_ch: int = 96,
        agg_ch: int = 112,
        corr_dim: int = 48,
        corr_groups: int = 8,
        gru_hidden: int = 96,
        gru_iters: int = 4,
        lookup_radius: int = 4,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        assert corr_dim % corr_groups == 0
        self.corr_dim = corr_dim
        self.corr_groups = corr_groups
        self.gru_hidden = gru_hidden
        self.gru_iters = gru_iters
        self.lookup_radius = lookup_radius
        self.n_offsets = 2 * lookup_radius + 1

        offsets = torch.arange(-lookup_radius, lookup_radius + 1, dtype=torch.float32).view(1, self.n_offsets, 1, 1)
        self.register_buffer("offsets", offsets, persistent=False)

        self.corr_proj = nn.Conv2d(feat_ch, corr_dim, kernel_size=1, bias=False)

        ctx_in_ch = feat_ch + agg_ch + 7
        self.ctx_net = nn.Sequential(
            RepConv2d(ctx_in_ch, gru_hidden * 2, stride=1, deploy=deploy),
            RepDSBlock(gru_hidden * 2, gru_hidden * 2, deploy=deploy),
        )

        raw_corr_ch = self.n_offsets * corr_groups + 2 * self.n_offsets  # 9*8 + 18 = 90
        self.corr_encoder = nn.Sequential(
            nn.Conv2d(raw_corr_ch, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.motion_encoder = nn.Sequential(
            nn.Conv2d(48 + 6, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.gru = AxialConvGRUCell(hidden_dim=gru_hidden, input_dim=gru_hidden + 48)
        self.delta_head = nn.Sequential(
            nn.Conv2d(gru_hidden, gru_hidden // 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(gru_hidden // 2, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def _lookup_1d_cost_vec(self, cost_vol: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Single-shot vectorized 1D linear-interpolated lookup across all (2r+1) offsets."""
        d_max = cost_vol.shape[1]
        c = coords + self.offsets.to(dtype=coords.dtype)  # (B, K, H, W)
        valid = ((c >= 0.0) & (c <= float(d_max - 1))).to(cost_vol.dtype)
        c_clamped = c.clamp(0.0, float(d_max - 1))
        idx_lo = torch.floor(c_clamped).long().clamp(0, d_max - 1)
        idx_hi = (idx_lo + 1).clamp(0, d_max - 1)
        alpha = (c_clamped - idx_lo.to(c_clamped.dtype)).to(cost_vol.dtype)
        v_lo = torch.gather(cost_vol, dim=1, index=idx_lo)
        v_hi = torch.gather(cost_vol, dim=1, index=idx_hi)
        return valid * ((1.0 - alpha) * v_lo + alpha * v_hi)

    def _lookup_1d_feature_corr_vec(
        self, cl: torch.Tensor, cr: torch.Tensor, disp_q: torch.Tensor, x_base: torch.Tensor
    ) -> torch.Tensor:
        """Single-shot vectorized 1D horizontal sub-pixel grouped cosine correlation lookup."""
        b, c, h, w = cr.shape
        g = self.corr_groups
        cg = c // g
        k = self.n_offsets

        x_r = x_base - (disp_q + self.offsets.to(dtype=disp_q.dtype))  # (B, K, H, W)
        valid = ((x_r >= 0.0) & (x_r <= float(w - 1))).to(cr.dtype)
        x_clamped = x_r.clamp(0.0, float(w - 1))
        x_lo = torch.floor(x_clamped).long().clamp(0, w - 1)
        x_hi = (x_lo + 1).clamp(0, w - 1)
        alpha = (x_clamped - x_lo.to(x_clamped.dtype)).to(cr.dtype)

        # Pack (K, W) along dim=-1 for ONE vectorized gather along width
        idx_lo = x_lo.permute(0, 2, 1, 3).reshape(b, 1, h, k * w).expand(-1, c, -1, -1)
        idx_hi = x_hi.permute(0, 2, 1, 3).reshape(b, 1, h, k * w).expand(-1, c, -1, -1)
        cr_lo = torch.gather(cr, dim=-1, index=idx_lo).view(b, g, cg, h, k, w)
        cr_hi = torch.gather(cr, dim=-1, index=idx_hi).view(b, g, cg, h, k, w)

        alpha_e = alpha.permute(0, 2, 1, 3).view(b, 1, 1, h, k, w)
        valid_e = valid.permute(0, 2, 1, 3).view(b, 1, 1, h, k, w)
        cr_samp = valid_e * ((1.0 - alpha_e) * cr_lo + alpha_e * cr_hi)

        cl_e = cl.view(b, g, cg, h, 1, w)
        # Mean over channel group cg -> (B, G, H, K, W) -> permute to (B, K, G, H, W) matching V3.1 channel order!
        g_corr = (cl_e * cr_samp).mean(dim=2).permute(0, 3, 1, 2, 4).contiguous()
        return g_corr.view(b, k * g, h, w)

    @staticmethod
    def _estimate_disp_normal(disp_q: torch.Tensor) -> torch.Tensor:
        dx = F.pad(disp_q[:, :, :, 1:] - disp_q[:, :, :, :-1], (1, 0, 0, 0)).clamp(-4.0, 4.0)
        dy = F.pad(disp_q[:, :, 1:, :] - disp_q[:, :, :-1, :], (0, 0, 1, 0)).clamp(-4.0, 4.0)
        nz = torch.ones_like(dx)
        return F.normalize(torch.cat([-dx, -dy, nz], dim=1), p=2, dim=1, eps=1e-6)

    def forward(
        self,
        fl4: torch.Tensor,
        fr4: torch.Tensor,
        agg_feat4: torch.Tensor,
        cost_prob_q: torch.Tensor,
        disp_init_q: torch.Tensor,
        disp_planar_q: torch.Tensor,
        normal_q: torch.Tensor,
        p_tom_q: torch.Tensor,
        p_mirror_q: torch.Tensor,
        unc_q: torch.Tensor,
        trans_q: torch.Tensor,
        max_disp_q: float,
    ) -> List[torch.Tensor]:
        _, _, _, w = fl4.shape
        cl = F.normalize(self.corr_proj(fl4), p=2, dim=1, eps=1e-6)
        cr = F.normalize(self.corr_proj(fr4), p=2, dim=1, eps=1e-6)

        cost_p1 = cost_prob_q
        cost_p2 = F.avg_pool3d(cost_prob_q.unsqueeze(1), kernel_size=(2, 1, 1), stride=(2, 1, 1)).squeeze(1)

        ctx_raw = self.ctx_net(torch.cat([fl4, agg_feat4, normal_q, p_tom_q, p_mirror_q, unc_q, trans_q], dim=1))
        h_state, ctx = torch.split(ctx_raw, [self.gru_hidden, self.gru_hidden], dim=1)
        h_state = torch.tanh(h_state)
        ctx = F.silu(ctx)

        x_base = torch.arange(w, device=fl4.device, dtype=disp_init_q.dtype).view(1, 1, 1, w)
        mirror_shield = (1.0 - 0.85 * p_mirror_q).clamp(0.15, 1.0)

        disp_cur = disp_init_q
        disp_steps: List[torch.Tensor] = []
        for _ in range(self.gru_iters):
            d_det = disp_cur.detach()
            feat_corr = self._lookup_1d_feature_corr_vec(cl, cr, d_det, x_base)
            c1_corr = self._lookup_1d_cost_vec(cost_p1, d_det)
            c2_corr = self._lookup_1d_cost_vec(cost_p2, 0.5 * d_det)

            corr_feat = mirror_shield * self.corr_encoder(torch.cat([feat_corr, c1_corr, c2_corr], dim=1))
            cur_norm = self._estimate_disp_normal(d_det)
            norm_err = (1.0 - (cur_norm * normal_q).sum(dim=1, keepdim=True)).clamp(0.0, 2.0)

            motion = self.motion_encoder(
                torch.cat(
                    [
                        corr_feat,
                        d_det / (max_disp_q + 1e-6),
                        (d_det - disp_planar_q) / 16.0,
                        cur_norm,
                        norm_err,
                    ],
                    dim=1,
                )
            )
            h_state = self.gru(h_state, torch.cat([ctx, motion], dim=1))
            delta_d = 6.0 * torch.tanh(self.delta_head(h_state))
            disp_cur = (disp_cur + delta_d).clamp(0.0, max_disp_q)
            disp_steps.append(disp_cur)

        return disp_steps


class HalfScaleEdgeUpsampler(nn.Module):
    """2-Stage 1/4 -> 1/2 -> 1/1 Edge-Guided Convex Upsampler with Mirror-Protected 1/2-Scale Residual Refinement.

    Uses the already-computed 1/2-scale optical stem feature s2 (containing high-res Riesz phase edges &
    specular-free chroma) to sharpen thin structures & indoor/ETH3D boundaries without corrupting mirror interiors.
    """

    def __init__(
        self,
        feat4_ch: int,
        stem2_ch: int = 48,
        refine_ch: int = 48,
        hidden_ch: int = 64,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        # Stage 1: 1/4 -> 1/2 convex mask (2x2 subpixels from 3x3 neighborhood)
        self.mask_q2h = nn.Sequential(
            nn.Conv2d(feat4_ch + 3, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, 9 * 4, kernel_size=1),
        )
        # Stage 2: 1/2-scale high-frequency edge refiner conditioned on s2 + disp_half + grads + ToM
        self.half_fuse = nn.Sequential(
            RepConv2d(stem2_ch + 5, refine_ch, stride=1, deploy=deploy),
            RepDSBlock(refine_ch, refine_ch, deploy=deploy),
        )
        self.half_delta = nn.Sequential(
            nn.Conv2d(refine_ch, refine_ch // 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(refine_ch // 2, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.half_delta[-1].weight)
        nn.init.zeros_(self.half_delta[-1].bias)

        # Stage 3: 1/2 -> 1/1 convex mask (2x2 subpixels from 3x3 neighborhood)
        self.mask_h2f = nn.Sequential(
            nn.Conv2d(refine_ch + 1, hidden_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch // 2, 9 * 4, kernel_size=1),
        )

    @staticmethod
    def _convex_upsample_2x(disp: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
        b, _, h, w = disp.shape
        mask = F.softmax(mask_logits.view(b, 1, 9, 2, 2, h, w), dim=2)
        unfolded = F.unfold(disp * 2.0, kernel_size=3, padding=1).view(b, 1, 9, 1, 1, h, w)
        up = (mask * unfolded).sum(dim=2)
        return up.permute(0, 1, 4, 2, 5, 3).contiguous().view(b, 1, h * 2, w * 2)

    def upsample_coarse_step(
        self, disp_quarter: torch.Tensor, feat_l4: torch.Tensor, trans_q: torch.Tensor, p_tom_q: torch.Tensor
    ) -> torch.Tensor:
        """Lightweight upsampling for intermediate GRU training steps (saves 3x half-scale VRAM)."""
        m_q2h = self.mask_q2h(torch.cat([feat_l4, disp_quarter, trans_q, p_tom_q], dim=1))
        disp_half = self._convex_upsample_2x(disp_quarter, m_q2h)
        return F.interpolate(disp_half * 2.0, scale_factor=2.0, mode="bilinear", align_corners=False)

    def forward(
        self,
        disp_quarter: torch.Tensor,
        feat_l4: torch.Tensor,
        feat_l2: torch.Tensor,
        trans_q: torch.Tensor,
        p_tom_q: torch.Tensor,
        p_mirror_q: torch.Tensor,
        max_disp_full: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m_q2h = self.mask_q2h(torch.cat([feat_l4, disp_quarter, trans_q, p_tom_q], dim=1))
        disp_half_init = self._convex_upsample_2x(disp_quarter, m_q2h)

        h2, w2 = feat_l2.shape[-2:]
        p_tom_2 = F.interpolate(p_tom_q, size=(h2, w2), mode="bilinear", align_corners=False)
        p_mirror_2 = F.interpolate(p_mirror_q, size=(h2, w2), mode="bilinear", align_corners=False)

        dx_h = F.pad(disp_half_init[:, :, :, 1:] - disp_half_init[:, :, :, :-1], (1, 0, 0, 0)).clamp(-6.0, 6.0)
        dy_h = F.pad(disp_half_init[:, :, 1:, :] - disp_half_init[:, :, :-1, :], (0, 0, 1, 0)).clamp(-6.0, 6.0)
        max_disp_half = 0.5 * max_disp_full

        feat_2 = self.half_fuse(
            torch.cat(
                [feat_l2, disp_half_init / (max_disp_half + 1e-6), dx_h / 6.0, dy_h / 6.0, p_tom_2, p_mirror_2],
                dim=1,
            )
        )
        # Mirror-protected residual refinement: crisp high-freq edges on ordinary scenes, safe on mirrors
        mirror_shield_2 = (1.0 - 0.85 * p_mirror_2).clamp(0.15, 1.0)
        delta_h = mirror_shield_2 * 2.5 * torch.tanh(self.half_delta(feat_2))
        disp_half = (disp_half_init + delta_h).clamp(0.0, max_disp_half)

        m_h2f = self.mask_h2f(torch.cat([feat_2, disp_half / (max_disp_half + 1e-6)], dim=1))
        disp_full = self._convex_upsample_2x(disp_half, m_h2f).clamp(0.0, max_disp_full)
        return disp_full, disp_half * 2.0

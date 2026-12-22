"""Self-contained core modules for PrismaStereo-V3.1.

Combines:
- 4-Scale Optical FPN (1/4, 1/8, 1/16, 1/32) with DMP-Stem (SUV + Multi-Scale Riesz Phase)
- CEPA: 1D Epipolar Cross-View Phase Attention at 1/8 scale
- Channel-Boosted 2D Aggregator with MSCA Multi-Scale Strip Context Excitation
- Dual-Mode RTD-Head: Unbiased unimodal Soft-Argmin (ordinary scenes) + Beer-Lambert dual-layer (transparent)
- Asymmetric Monocular Normal / ToM / Disparity-Edge Head with 1/32 global + 4x4 pyramid context
- TileGridWLSAlign: 4x4 local-tile + global-fallback centered Ridge WLS alignment
- BGPS-v2: High-penetration 4-way parallel planar scan with Lambertian-bypass 1/4 protection
- MirrorProtectedSubpixelGRU (MP-GRU): 4-step 1/4 sub-pixel correlation & 2-level cost lookup with mirror shield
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


class OpticalFPNExtractorV31(nn.Module):
    """4-scale (1/4, 1/8, 1/16, 1/32) optical FPN with top-down semantic fusion."""

    def __init__(
        self,
        stem_channels: int = 48,
        fpn_channels: Tuple[int, int, int, int] = (96, 144, 192, 240),
        deploy: bool = False,
    ) -> None:
        super().__init__()
        c4, c8, c16, c32 = fpn_channels
        self.dmp_stem = DichromaticMonogenicStem()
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        opt_feats, spec_mask, phase_all = self.dmp_stem(img)
        s4 = self.stage4(self.stem(opt_feats))
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        s32 = self.stage32(s16)

        f16 = self.fuse16(s16 + F.interpolate(self.lat32_to_16(s32), size=s16.shape[-2:], mode="bilinear", align_corners=False))
        f8 = self.fuse8(s8 + F.interpolate(self.lat16_to_8(f16), size=s8.shape[-2:], mode="bilinear", align_corners=False))
        return s4, f8, f16, s32, spec_mask, phase_all

    def fuse_to_quarter(self, s4: torch.Tensor, f8: torch.Tensor) -> torch.Tensor:
        return self.fuse4(s4 + F.interpolate(self.lat8_to_4(f8), size=s4.shape[-2:], mode="bilinear", align_corners=False))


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


class SpecularGatedCostVolume(nn.Module):
    def __init__(self, feat_channels: int, max_disp_quarter: int, groups: int = 8) -> None:
        super().__init__()
        self.max_disp_quarter = max_disp_quarter
        self.groups = groups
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
        al = F.normalize(self.app_proj(feat_l).view(b, g, cg, h, w), p=2, dim=2, eps=1e-6)
        ar = F.normalize(self.app_proj(feat_r).view(b, g, cg, h, w), p=2, dim=2, eps=1e-6)
        pl = F.normalize(self.phase_proj(feat_l), p=2, dim=1, eps=1e-6)
        pr = F.normalize(self.phase_proj(feat_r), p=2, dim=1, eps=1e-6)

        gw = F.softmax(self.group_weights, dim=1)
        lam_s = torch.sigmoid(self.spec_suppress)
        lam_p = F.softplus(self.phase_weight)

        slices: List[torch.Tensor] = []
        for d in range(self.max_disp_quarter):
            if d == 0:
                app_sim = ((al * ar).sum(dim=2) * gw).sum(dim=1, keepdim=True)
                ph_sim = (pl * pr).sum(dim=1, keepdim=True)
                spec_diff = torch.maximum(spec_l_q, spec_r_q)
                slices.append((1.0 - lam_s * spec_diff) * app_sim + lam_p * ph_sim)
            elif d >= w:
                slices.append(torch.zeros((b, 1, h, w), dtype=feat_l.dtype, device=feat_l.device))
            else:
                app_v = ((al[:, :, :, :, d:] * ar[:, :, :, :, :-d]).sum(dim=2) * gw).sum(dim=1, keepdim=True)
                ph_v = (pl[:, :, :, d:] * pr[:, :, :, :-d]).sum(dim=1, keepdim=True)
                sd_v = torch.maximum(spec_l_q[:, :, :, d:], spec_r_q[:, :, :, :-d])
                app_sim = F.pad(app_v, (d, 0, 0, 0), mode="constant", value=0.0)
                ph_sim = F.pad(ph_v, (d, 0, 0, 0), mode="constant", value=0.0)
                spec_diff = F.pad(sd_v, (d, 0, 0, 0), mode="constant", value=1.0)
                slices.append((1.0 - lam_s * spec_diff) * app_sim + lam_p * ph_sim)
        return torch.cat(slices, dim=1)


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

        # Mode 1: Exact unbiased unimodal Soft-Argmin (zero front-bias on ordinary opaque scenes)
        cost_prob = F.softmax(logits_f, dim=1)
        disp_soft = (cost_prob * self.disp_asc.float()).sum(dim=1, keepdim=True)

        # Mode 2: Front-to-Back Beer-Lambert cumulative transmittance (locks onto front glass pane)
        logits_nf = torch.flip(logits_f, dims=[1])
        alpha = torch.sigmoid(logits_nf + self.opacity_bias.float())

        log_surv = torch.log((1.0 - alpha).clamp(min=1e-5, max=1.0))
        cum_log_surv = torch.cumsum(log_surv, dim=1)
        excl_log_t = F.pad(cum_log_surv[:, :-1], (0, 0, 0, 0, 1, 0), mode="constant", value=0.0)
        trans = torch.exp(excl_log_t)

        w_ray = trans * alpha
        w_ray_sum = w_ray.sum(dim=1, keepdim=True) + 1e-6
        w_ray_norm = w_ray / w_ray_sum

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

        # 1. Global centered WLS fallback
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

        # 2. Local 4x4 tile centered WLS (absorbs indoor depth curvature smoothly)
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

        # Smooth confidence blend: tiles without reliable Lambertian anchors fall back to global WLS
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


class BoundaryAnchoredPlanarScanV2(nn.Module):
    """BGPS-v2: High-penetration 4-way planar scan with sharpened ToM gate & Lambertian bypass protection."""

    def __init__(self, max_disp_eighth: float, ref_scan_len: float = 64.0) -> None:
        super().__init__()
        self.max_disp_eighth = max_disp_eighth
        self.ref_scan_len = ref_scan_len
        self.slope_scale = nn.Parameter(torch.tensor(0.35))
        self.reach_temp = nn.Parameter(torch.tensor(0.25))
        self.gate_sharpness = nn.Parameter(torch.tensor(2.0))
        self.gate_thresh = nn.Parameter(torch.tensor(0.42))

        # 2-way prior fusion between [4-way planar scan, local-global WLS mono]
        self.prior_gate = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 2, kernel_size=1),
        )
        # ToM-gated replacement confidence (always multiplied by p_tom so ordinary scenes stay untouched)
        self.replace_gate = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, kernel_size=1),
        )

    @staticmethod
    def _scan_direction(
        disp_obs: torch.Tensor,
        slope_obs: torch.Tensor,
        gate: torch.Tensor,
        anchor_w: torch.Tensor,
        axis: int,
        reverse: bool,
        reach_decay: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_d, x_s, x_g, x_w = disp_obs, slope_obs, gate, anchor_w
        if axis == -2:
            x_d, x_s, x_g, x_w = x_d.transpose(-1, -2), x_s.transpose(-1, -2), x_g.transpose(-1, -2), x_w.transpose(-1, -2)
        if reverse:
            x_d = torch.flip(x_d, dims=[-1])
            x_s = -torch.flip(x_s, dims=[-1])
            x_g = torch.flip(x_g, dims=[-1])
            x_w = torch.flip(x_w, dims=[-1])

        a = torch.cat([torch.zeros_like(x_g[..., :1]), x_g[..., 1:]], dim=-1)
        one_minus_a = 1.0 - a
        s_hat = parallel_associative_scan_1d(a, one_minus_a * x_s)
        d_hat = parallel_associative_scan_1d(a, a * s_hat + one_minus_a * x_d)
        c_hat = parallel_associative_scan_1d(reach_decay * a, one_minus_a * x_w)

        if reverse:
            d_hat = torch.flip(d_hat, dims=[-1])
            c_hat = torch.flip(c_hat, dims=[-1])
        if axis == -2:
            d_hat = d_hat.transpose(-1, -2)
            c_hat = c_hat.transpose(-1, -2)
        return d_hat, c_hat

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
        h8, w8 = disp_fg_8.shape[-2:]
        scale_exp = self.ref_scan_len / float(max(h8, w8))
        # High penetration: 0.994^60 ~= 0.70 -> crosses 480+ px wide mirrors cleanly
        max_retain = 0.994 ** scale_exp
        reach_decay = 0.985 ** scale_exp

        k_sharp = F.softplus(self.gate_sharpness) + 4.0
        sharp_tom = torch.sigmoid(k_sharp * (p_tom - self.gate_thresh.clamp(0.15, 0.75)))
        edge_block = (1.0 - edge_prob).clamp(0.0, 1.0) ** 2
        gate = (max_retain * sharp_tom * edge_block).clamp(0.0, max_retain)

        dx_disp = F.pad(disp_fg_8[:, :, :, 1:] - disp_fg_8[:, :, :, :-1], (1, 0, 0, 0))
        dy_disp = F.pad(disp_fg_8[:, :, 1:, :] - disp_fg_8[:, :, :-1, :], (0, 0, 1, 0))
        nz_safe = normal_8[:, 2:3].abs() + 0.35
        dx_norm = -self.slope_scale * (normal_8[:, 0:1] / nz_safe)
        dy_norm = -self.slope_scale * (normal_8[:, 1:2] / nz_safe)
        slope_x = (1.0 - p_tom) * dx_disp.clamp(-4.0, 4.0) + p_tom * dx_norm.clamp(-4.0, 4.0)
        slope_y = (1.0 - p_tom) * dy_disp.clamp(-4.0, 4.0) + p_tom * dy_norm.clamp(-4.0, 4.0)

        d_lr, c_lr = self._scan_direction(disp_fg_8, slope_x, gate, anchor_w, axis=-1, reverse=False, reach_decay=reach_decay)
        d_rl, c_rl = self._scan_direction(disp_fg_8, slope_x, gate, anchor_w, axis=-1, reverse=True, reach_decay=reach_decay)
        d_tb, c_tb = self._scan_direction(disp_fg_8, slope_y, gate, anchor_w, axis=-2, reverse=False, reach_decay=reach_decay)
        d_bt, c_bt = self._scan_direction(disp_fg_8, slope_y, gate, anchor_w, axis=-2, reverse=True, reach_decay=reach_decay)

        temp = F.softplus(self.reach_temp) + 0.05
        reach_stack = torch.cat([c_lr, c_rl, c_tb, c_bt], dim=1)
        dir_weights = F.softmax(reach_stack.float() / temp.float(), dim=1).to(disp_fg_8.dtype)
        disp_stack = torch.cat([d_lr, d_rl, d_tb, d_bt], dim=1)
        disp_scan = (dir_weights * disp_stack).sum(dim=1, keepdim=True).clamp(0.0, self.max_disp_eighth)
        mean_reach = reach_stack.mean(dim=1, keepdim=True)

        gate_in = torch.cat(
            [
                p_tom,
                edge_prob,
                stereo_unc_8,
                spec_8,
                mean_reach,
                (disp_scan - disp_fg_8).abs() / (self.max_disp_eighth + 1e-6),
            ],
            dim=1,
        )
        prior_w = F.softmax(self.prior_gate(gate_in).float(), dim=1).to(disp_fg_8.dtype)
        disp_nonlam = prior_w[:, 0:1] * disp_scan + prior_w[:, 1:2] * disp_mono_aligned

        # Lambertian protection: when p_tom ~= 0 (ordinary scenes), replace_alpha -> 0 cleanly
        replace_alpha = (p_tom * torch.sigmoid(self.replace_gate(gate_in))).clamp(0.0, 1.0)
        disp_planar = ((1.0 - replace_alpha) * disp_fg_8 + replace_alpha * disp_nonlam).clamp(0.0, self.max_disp_eighth)

        return {
            "disp_planar_8": disp_planar,
            "disp_scan_8": disp_scan,
            "replace_alpha_8": replace_alpha,
            "mean_reach_8": mean_reach,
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
        # Horizontal pass
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz_h(hx))
        r = torch.sigmoid(self.convr_h(hx))
        q = torch.tanh(self.convq_h(torch.cat([r * h, x], dim=1)))
        h = (1.0 - z) * h + z * q

        # Vertical pass
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz_v(hx))
        r = torch.sigmoid(self.convr_v(hx))
        q = torch.tanh(self.convq_v(torch.cat([r * h, x], dim=1)))
        return (1.0 - z) * h + z * q


class MirrorProtectedSubpixelGRU(nn.Module):
    """MP-GRU: 4-step 1/4-scale sub-pixel 1D feature correlation & 2-level cost lookup with mirror shield.

    - Ordinary scenes (p_mirror ~= 0): Full-strength RAFT/IGEV-style sub-pixel iterative matching.
    - Mirror interiors (p_mirror ~= 1): (1 - 0.85 * p_mirror) suppresses virtual reflected peaks while
      SCG surface-normal discrepancy + axial ConvGRU preserve the crisp true mirror plane.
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

        # Shared L/R projection ensures symmetric cosine correlation space
        self.corr_proj = nn.Conv2d(feat_ch, corr_dim, kernel_size=1, bias=False)

        ctx_in_ch = feat_ch + agg_ch + 7  # fl4 + agg_feat4 + normal(3) + p_tom + p_mirror + unc + trans
        self.ctx_net = nn.Sequential(
            RepConv2d(ctx_in_ch, gru_hidden * 2, stride=1, deploy=deploy),
            RepDSBlock(gru_hidden * 2, gru_hidden * 2, deploy=deploy),
        )

        n_offsets = 2 * lookup_radius + 1
        raw_corr_ch = n_offsets * corr_groups + 2 * n_offsets  # 9*8 + 18 = 90
        self.corr_encoder = nn.Sequential(
            nn.Conv2d(raw_corr_ch, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        # Motion input: corr_feat(48) + d_norm(1) + d_planar_diff(1) + cur_norm(3) + norm_err(1) = 54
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

    @staticmethod
    def _lookup_1d_cost(cost_vol: torch.Tensor, coords: torch.Tensor, radius: int) -> torch.Tensor:
        """Differentiable 1D linear-interpolated lookup along disparity dim=1."""
        d_max = cost_vol.shape[1]
        out_slices: List[torch.Tensor] = []
        for dz in range(-radius, radius + 1):
            c = coords + float(dz)
            valid = ((c >= 0.0) & (c <= float(d_max - 1))).to(cost_vol.dtype)
            c_clamped = c.clamp(0.0, float(d_max - 1))
            idx_lo = torch.floor(c_clamped).long().clamp(0, d_max - 1)
            idx_hi = (idx_lo + 1).clamp(0, d_max - 1)
            alpha = (c_clamped - idx_lo.to(c_clamped.dtype)).to(cost_vol.dtype)
            v_lo = torch.gather(cost_vol, dim=1, index=idx_lo)
            v_hi = torch.gather(cost_vol, dim=1, index=idx_hi)
            out_slices.append(valid * ((1.0 - alpha) * v_lo + alpha * v_hi))
        return torch.cat(out_slices, dim=1)

    def _lookup_1d_feature_corr(
        self, cl: torch.Tensor, cr: torch.Tensor, disp_q: torch.Tensor, x_base: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable 1D horizontal sub-pixel grouped cosine correlation lookup via torch.gather + lerp."""
        b, c, h, w = cr.shape
        g = self.corr_groups
        cg = c // g
        r = self.lookup_radius
        out_slices: List[torch.Tensor] = []
        for dz in range(-r, r + 1):
            x_r = x_base - (disp_q + float(dz))
            valid = ((x_r >= 0.0) & (x_r <= float(w - 1))).to(cr.dtype)
            x_clamped = x_r.clamp(0.0, float(w - 1))
            x_lo = torch.floor(x_clamped).long().clamp(0, w - 1)
            x_hi = (x_lo + 1).clamp(0, w - 1)
            alpha = (x_clamped - x_lo.to(x_clamped.dtype)).to(cr.dtype)

            cr_lo = torch.gather(cr, dim=-1, index=x_lo.expand(-1, c, -1, -1))
            cr_hi = torch.gather(cr, dim=-1, index=x_hi.expand(-1, c, -1, -1))
            cr_samp = valid * ((1.0 - alpha) * cr_lo + alpha * cr_hi)
            g_corr = (cl * cr_samp).view(b, g, cg, h, w).mean(dim=2)
            out_slices.append(g_corr)
        return torch.cat(out_slices, dim=1)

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
        b, _, h, w = fl4.shape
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
            feat_corr = self._lookup_1d_feature_corr(cl, cr, d_det, x_base)
            c1_corr = self._lookup_1d_cost(cost_p1, d_det, self.lookup_radius)
            c2_corr = self._lookup_1d_cost(cost_p2, 0.5 * d_det, self.lookup_radius)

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


class ConvexMaskUpsampler(nn.Module):
    def __init__(self, feat_ch: int, hidden_ch: int = 80, scale: int = 4) -> None:
        super().__init__()
        self.scale = scale
        self.mask_net = nn.Sequential(
            nn.Conv2d(feat_ch + 3, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, 9 * scale * scale, kernel_size=1),
        )

    def forward(
        self, disp_quarter: torch.Tensor, feat_l4: torch.Tensor, trans_q: torch.Tensor, p_tom_q: torch.Tensor
    ) -> torch.Tensor:
        b, _, h, w = disp_quarter.shape
        s = self.scale
        mask = self.mask_net(torch.cat([feat_l4, disp_quarter, trans_q, p_tom_q], dim=1))
        mask = F.softmax(mask.view(b, 1, 9, s, s, h, w), dim=2)
        unfolded = F.unfold(disp_quarter * float(s), kernel_size=3, padding=1).view(b, 1, 9, 1, 1, h, w)
        up = (mask * unfolded).sum(dim=2)
        return up.permute(0, 1, 4, 2, 5, 3).contiguous().view(b, 1, h * s, w * s)

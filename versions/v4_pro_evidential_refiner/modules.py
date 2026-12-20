"""Self-contained core modules for PrismaStereo-V4-Pro (V3 + CEPA Epipolar Attention + Evidential NIG Lookup Refiner)."""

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


class OpticalFPNExtractor(nn.Module):
    def __init__(
        self,
        stem_channels: int = 48,
        fpn_channels: Tuple[int, int, int] = (96, 160, 240),
        deploy: bool = False,
    ) -> None:
        super().__init__()
        c4, c8, c16 = fpn_channels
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
        self.lat16_to_8 = nn.Conv2d(c16, c8, kernel_size=1)
        self.fuse8 = RepDSBlock(c8, c8, deploy=deploy)
        self.lat8_to_4 = nn.Conv2d(c8, c4, kernel_size=1)
        self.fuse4 = RepDSBlock(c4, c4, deploy=deploy)

    def encode_pyramid(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        opt_feats, spec_mask, phase_all = self.dmp_stem(img)
        s4 = self.stage4(self.stem(opt_feats))
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        f8 = self.fuse8(s8 + F.interpolate(self.lat16_to_8(s16), size=s8.shape[-2:], mode="bilinear", align_corners=False))
        return s4, f8, s16, spec_mask, phase_all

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

        attn_logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(hd))  # (B, H, nH, W_l, W_r)

        # Phase similarity bias along epipolar row
        pl = F.normalize(phase_l_8, p=2, dim=1, eps=1e-6).permute(0, 2, 3, 1)  # (B, H, W, 8)
        pr = F.normalize(phase_r_8, p=2, dim=1, eps=1e-6).permute(0, 2, 3, 1)
        phase_sim = torch.matmul(pl, pr.transpose(-1, -2)).unsqueeze(2)  # (B, H, 1, W_l, W_r)
        attn_logits = attn_logits + self.phase_bias_scale * phase_sim

        # Suppress right-view specular glare tokens from being attended
        sr_pen = spec_r_8.permute(0, 2, 1, 3).unsqueeze(-2)  # (B, H, 1, 1, W_r)
        attn_logits = attn_logits - F.softplus(self.spec_penalty) * sr_pen

        # Epipolar disparity window constraint: -1 <= x_l - x_r <= max_disp_eighth
        idx = torch.arange(w, device=fl8.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (W_l, W_r) = x_l - x_r
        valid_epi = (diff >= -1) & (diff <= self.max_disp_eighth)
        attn_logits = attn_logits.masked_fill(~valid_epi.view(1, 1, 1, w, w), -1e4)

        attn = F.softmax(attn_logits, dim=-1)
        out = torch.matmul(attn, v)  # (B, H, nH, W_l, hd)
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


class LeftContextExcitation(nn.Module):
    def __init__(self, feat_ch: int, cost_ch: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(feat_ch, cost_ch, kernel_size=1), nn.Sigmoid())

    def forward(self, cost: torch.Tensor, feat_l: torch.Tensor) -> torch.Tensor:
        return cost * (0.5 + self.gate(feat_l))


class ChannelBoosted2DAggregator(nn.Module):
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
        self.excite4 = LeftContextExcitation(c4, a4)
        self.enc4 = nn.Sequential(RepDSBlock(a4, a4, deploy=deploy), RepDSBlock(a4, a4, deploy=deploy))

        self.down8 = RepConv2d(a4, a8, stride=2, deploy=deploy)
        self.excite8 = LeftContextExcitation(c8, a8)
        self.enc8 = nn.Sequential(RepDSBlock(a8, a8, deploy=deploy), RepDSBlock(a8, a8, deploy=deploy))

        self.down16 = RepConv2d(a8, a16, stride=2, deploy=deploy)
        self.excite16 = LeftContextExcitation(c16, a16)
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
    ) -> torch.Tensor:
        x4 = self.enc4(self.excite4(self.in_proj(cost), f4))
        x8 = self.enc8(self.excite8(self.down8(x4), f8))
        x16 = self.bottleneck(self.excite16(self.down16(x8), f16))

        u8 = F.interpolate(x16, size=x8.shape[-2:], mode="bilinear", align_corners=False)
        u8 = self.up8(torch.cat([u8, x8], dim=1))
        u4 = F.interpolate(u8, size=x4.shape[-2:], mode="bilinear", align_corners=False)
        u4 = self.up4(torch.cat([u4, x4], dim=1))
        return self.out_head(u4)


class RayTransmittanceDisparityHead(nn.Module):
    def __init__(self, max_disp_quarter: int, extinction_gamma: float = 3.0) -> None:
        super().__init__()
        self.max_disp_quarter = max_disp_quarter
        self.extinction_gamma = extinction_gamma
        self.opacity_bias = nn.Parameter(torch.tensor(-1.5))
        disp_nf = torch.arange(max_disp_quarter - 1, -1, -1, dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("disp_near_to_far", disp_nf, persistent=False)

    def forward(self, cost_logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        orig_dtype = cost_logits.dtype
        logits_nf = torch.flip(cost_logits.float(), dims=[1])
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
        disp_fg = (w_fg * d_grid).sum(dim=1, keepdim=True) / (w_fg.sum(dim=1, keepdim=True) + 1e-6)

        w_bg = (1.0 - trans_gamma) * w_ray
        w_bg_sum = w_bg.sum(dim=1, keepdim=True)
        transparency = (w_bg_sum / w_ray_sum).clamp(0.0, 1.0)
        disp_bg_raw = (w_bg * d_grid).sum(dim=1, keepdim=True) / (w_bg_sum + 1e-6)
        disp_bg = torch.minimum(transparency * disp_bg_raw + (1.0 - transparency) * disp_fg, disp_fg)

        entropy = -(w_ray_norm * torch.log(w_ray_norm.clamp(min=1e-6))).sum(dim=1, keepdim=True)
        stereo_uncertainty = (entropy / math.log(float(self.max_disp_quarter))).clamp(0.0, 1.0)

        return {
            "disp_fg_quarter": disp_fg.to(orig_dtype),
            "disp_bg_quarter": disp_bg.to(orig_dtype),
            "transparency_quarter": transparency.to(orig_dtype),
            "stereo_uncertainty_quarter": stereo_uncertainty.to(orig_dtype),
        }


class AsymmetricMonocularNormalHead(nn.Module):
    def __init__(self, c8: int, c16: int, hidden: int = 160, deploy: bool = False) -> None:
        super().__init__()
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c16, hidden // 2, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.mid_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(c16, hidden // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden // 2),
            nn.SiLU(inplace=True),
        )
        self.proj16 = nn.Conv2d(c16, hidden // 2, kernel_size=1, bias=False)
        self.proj8 = nn.Conv2d(c8, hidden // 2, kernel_size=1, bias=False)

        self.trunk = nn.Sequential(
            RepConv2d(hidden * 2, hidden, stride=1, deploy=deploy),
            RepDSBlock(hidden, hidden, deploy=deploy),
            RepDSBlock(hidden, hidden, deploy=deploy),
        )
        self.normal_head = nn.Conv2d(hidden, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.normal_head.weight)
        with torch.no_grad():
            self.normal_head.bias.copy_(torch.tensor([0.0, 0.0, 1.0]))

        self.mono_disp_head = nn.Sequential(
            nn.Conv2d(hidden, hidden // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden // 2, 1, kernel_size=1),
        )
        self.tom_head = nn.Conv2d(hidden, 4, kernel_size=3, padding=1)
        with torch.no_grad():
            self.tom_head.bias.copy_(torch.tensor([1.0, -0.5, -0.5, -0.5]))

        self.edge_head = nn.Conv2d(hidden, 1, kernel_size=3, padding=1)

    def forward(self, fl8: torch.Tensor, fl16: torch.Tensor) -> Dict[str, torch.Tensor]:
        h8, w8 = fl8.shape[-2:]
        g1 = self.global_pool(fl16).expand(-1, -1, h8, w8)
        g4 = F.interpolate(self.mid_pool(fl16), size=(h8, w8), mode="bilinear", align_corners=False)
        p16 = F.interpolate(self.proj16(fl16), size=(h8, w8), mode="bilinear", align_corners=False)
        p8 = self.proj8(fl8)

        feat = self.trunk(torch.cat([p8, p16, g4, g1], dim=1))
        normal = F.normalize(self.normal_head(feat), p=2, dim=1, eps=1e-6)
        mono_disp_rel = F.softplus(self.mono_disp_head(feat)) + 1e-3
        tom_logits = self.tom_head(feat)
        p_tom = (1.0 - F.softmax(tom_logits, dim=1)[:, 0:1]).clamp(0.0, 1.0)
        edge_prob = torch.sigmoid(self.edge_head(feat))

        return {
            "surface_normal": normal,
            "mono_disp_rel": mono_disp_rel,
            "tom_logits": tom_logits,
            "p_tom": p_tom,
            "edge_prob": edge_prob,
        }


class ClosedFormWLSAlign(nn.Module):
    def __init__(self, ridge_s: float = 1e-2, ridge_t: float = 1e-2) -> None:
        super().__init__()
        self.ridge_s = ridge_s
        self.ridge_t = ridge_t

    def forward(
        self,
        mono_rel: torch.Tensor,
        stereo_disp: torch.Tensor,
        anchor_weight: torch.Tensor,
        max_disp_scale: float,
    ) -> torch.Tensor:
        orig_dtype = mono_rel.dtype
        b = mono_rel.shape[0]
        x = mono_rel.float().view(b, -1)
        y = stereo_disp.float().view(b, -1)
        w = anchor_weight.float().view(b, -1).clamp(min=1e-4)
        w_norm = w / (w.sum(dim=1, keepdim=True) + 1e-6)

        mean_x = (w_norm * x).sum(dim=1, keepdim=True)
        mean_y = (w_norm * y).sum(dim=1, keepdim=True)
        dx = x - mean_x
        dy = y - mean_y

        var_x = (w_norm * dx * dx).sum(dim=1, keepdim=True)
        cov_xy = (w_norm * dx * dy).sum(dim=1, keepdim=True)

        scale = ((cov_xy + self.ridge_s) / (var_x + self.ridge_s + 1e-6)).clamp(0.05, 20.0)
        aligned = mean_y + scale * dx
        return F.relu(aligned.view_as(mono_rel)).clamp(0.0, max_disp_scale).to(orig_dtype)


def parallel_associative_scan_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele parallel associative prefix scan for y_t = a_t * y_{t-1} + b_t along dim=-1."""
    length = b.shape[-1]
    if length <= 1:
        return b
    cur_a, cur_b = a, b
    stride = 1
    while stride < length:
        new_b_tail = cur_a[..., stride:] * cur_b[..., :-stride] + cur_b[..., stride:]
        new_a_tail = cur_a[..., stride:] * cur_a[..., :-stride]
        cur_b = torch.cat([cur_b[..., :stride], new_b_tail], dim=-1)
        cur_a = torch.cat([cur_a[..., :stride], new_a_tail], dim=-1)
        stride <<= 1
    return cur_b


class BoundaryAnchoredPlanarScan(nn.Module):
    def __init__(self, max_disp_eighth: float, ref_scan_len: float = 64.0) -> None:
        super().__init__()
        self.max_disp_eighth = max_disp_eighth
        self.ref_scan_len = ref_scan_len
        self.slope_scale = nn.Parameter(torch.tensor(0.35))
        self.reach_temp = nn.Parameter(torch.tensor(0.25))
        self.fuse_gate = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 3, kernel_size=1),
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
            x_d, x_s, x_g, x_w = torch.flip(x_d, [-1]), -torch.flip(x_s, [-1]), torch.flip(x_g, [-1]), torch.flip(x_w, [-1])

        a = torch.cat([torch.zeros_like(x_g[..., :1]), x_g[..., 1:]], dim=-1)
        one_minus_a = 1.0 - a
        s_hat = parallel_associative_scan_1d(a, one_minus_a * x_s)
        d_hat = parallel_associative_scan_1d(a, a * s_hat + one_minus_a * x_d)
        c_hat = parallel_associative_scan_1d(reach_decay * a, one_minus_a * x_w)

        if reverse:
            d_hat, c_hat = torch.flip(d_hat, [-1]), torch.flip(c_hat, [-1])
        if axis == -2:
            d_hat, c_hat = d_hat.transpose(-1, -2), c_hat.transpose(-1, -2)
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
        max_retain = 0.985 ** scale_exp
        reach_decay = 0.96 ** scale_exp

        gate = (max_retain * p_tom * (1.0 - edge_prob)).clamp(0.0, max_retain)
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
        dir_weights = F.softmax(reach_stack / temp, dim=1)
        disp_scan = (dir_weights * torch.cat([d_lr, d_rl, d_tb, d_bt], dim=1)).sum(dim=1, keepdim=True).clamp(
            0.0, self.max_disp_eighth
        )

        gate_in = torch.cat(
            [p_tom, edge_prob, stereo_unc_8, spec_8, reach_stack.mean(dim=1, keepdim=True), (disp_scan - disp_fg_8).abs() / (self.max_disp_eighth + 1e-6)],
            dim=1,
        )
        fuse_w = F.softmax(self.fuse_gate(gate_in), dim=1)
        disp_planar = (
            fuse_w[:, 0:1] * disp_fg_8 + fuse_w[:, 1:2] * disp_scan + fuse_w[:, 2:3] * disp_mono_aligned
        ).clamp(0.0, self.max_disp_eighth)
        return {"disp_planar_8": disp_planar, "disp_scan_8": disp_scan}


class EvidentialNormalLookupRefiner(nn.Module):
    """1-Step Local Disparity Lookup + Normal-Guided Evidential NIG (gamma, nu, alpha, beta) Refiner."""

    def __init__(self, feat_ch: int, hidden_ch: int = 112, radius: int = 4, deploy: bool = False) -> None:
        super().__init__()
        self.radius = radius
        num_offsets = 2 * radius + 1
        self.feat_norm_proj = nn.Conv2d(feat_ch, feat_ch // 2, kernel_size=1, bias=False)
        in_ch = feat_ch + num_offsets + 8  # fl4 + local_corr(9) + [disp_fg, disp_planar, normal(3), p_tom, unc, trans]

        self.trunk = nn.Sequential(
            RepConv2d(in_ch, hidden_ch, stride=1, deploy=deploy),
            RepDSBlock(hidden_ch, hidden_ch, deploy=deploy),
            RepDSBlock(hidden_ch, hidden_ch, deploy=deploy),
            RepDSBlock(hidden_ch, hidden_ch, deploy=deploy),
        )
        self.nig_head = nn.Conv2d(hidden_ch, 4, kernel_size=3, padding=1)
        nn.init.zeros_(self.nig_head.weight)
        with torch.no_grad():
            self.nig_head.bias.copy_(torch.tensor([0.0, 0.5, 1.0, 0.2]))

        offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
        self.register_buffer("offsets", offsets, persistent=False)

    def _local_correlation_lookup(
        self, fl4: torch.Tensor, fr4: torch.Tensor, disp_center_q: torch.Tensor
    ) -> torch.Tensor:
        b, _, h, w = fl4.shape
        fl_n = F.normalize(self.feat_norm_proj(fl4), p=2, dim=1, eps=1e-6)
        fr_n = F.normalize(self.feat_norm_proj(fr4), p=2, dim=1, eps=1e-6)

        grid_y = torch.linspace(-1.0, 1.0, h, device=fl4.device, dtype=fl4.dtype).view(1, h, 1).expand(b, h, w)
        x_coords = torch.arange(w, device=fl4.device, dtype=fl4.dtype).view(1, 1, 1, w)
        denom_x = max(float(w - 1), 1.0)

        corr_list: List[torch.Tensor] = []
        for off in self.offsets:
            x_r = x_coords - (disp_center_q + off.to(fl4.dtype))
            grid_x = (2.0 * x_r / denom_x - 1.0).squeeze(1)  # (B, H, W)
            grid = torch.stack([grid_x, grid_y], dim=-1)
            fr_sampled = F.grid_sample(fr_n, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            corr_list.append((fl_n * fr_sampled).sum(dim=1, keepdim=True))
        return torch.cat(corr_list, dim=1)  # (B, 2*r+1, H, W)

    def forward(
        self,
        fl4: torch.Tensor,
        fr4: torch.Tensor,
        disp_fg_q: torch.Tensor,
        disp_planar_q: torch.Tensor,
        normal_q: torch.Tensor,
        p_tom_q: torch.Tensor,
        unc_q: torch.Tensor,
        trans_q: torch.Tensor,
        max_disp_q: float,
    ) -> Dict[str, torch.Tensor]:
        orig_dtype = disp_planar_q.dtype
        local_corr = self._local_correlation_lookup(fl4, fr4, disp_planar_q)
        x = torch.cat([fl4, local_corr, disp_fg_q, disp_planar_q, normal_q, p_tom_q, unc_q, trans_q], dim=1)
        raw = self.nig_head(self.trunk(x)).float()

        delta_gamma = 4.0 * torch.tanh(raw[:, 0:1])
        gamma = (disp_planar_q.float() + delta_gamma).clamp(0.0, max_disp_q)
        nu = F.softplus(raw[:, 1:2]) + 0.1
        alpha = F.softplus(raw[:, 2:3]) + 1.1
        beta = F.softplus(raw[:, 3:4]) + 0.05

        aleatoric_var = beta / (alpha - 1.0)
        epistemic_var = beta / (nu * (alpha - 1.0))

        return {
            "disp_refined_q": gamma.to(orig_dtype),
            "nig_gamma": (gamma * 4.0).to(orig_dtype),
            "nig_nu": nu.to(orig_dtype),
            "nig_alpha": alpha.to(orig_dtype),
            "nig_beta": beta.to(orig_dtype),
            "uncertainty_aleatoric": aleatoric_var.to(orig_dtype),
            "uncertainty_epistemic": epistemic_var.to(orig_dtype),
        }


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

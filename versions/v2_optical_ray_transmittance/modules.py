"""Self-contained core modules for PrismaStereo-V2 (DMP-Stem + Specular-Gated CV + RTD-Head)."""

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
    """Depthwise RepConv2d + Pointwise 1x1 mixing block with optional residual skip."""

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
    """DMP-Stem: Adaptive SUV Specular-Free Projection + Pure-2D Multi-Scale Riesz Local Phase.

    Outputs:
      - optical_feats: (B, 15, H, W) combining RGB(3), diffuse orthogonal I_perp(3),
        specular mask S_spec(1), and 2-scale Riesz local phase + energy (2 x 4 = 8).
      - spec_mask: (B, 1, H, W) explicit highlight glare confidence in (0, 1).
    """

    def __init__(self) -> None:
        super().__init__()
        self.illum_net = nn.Sequential(
            nn.Linear(6, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 3),
        )
        nn.init.zeros_(self.illum_net[-1].weight)
        nn.init.zeros_(self.illum_net[-1].bias)
        self.register_buffer("neutral_white", torch.full((1, 3, 1, 1), 1.0 / math.sqrt(3.0)))

        # Learnable physical glare detection scalars
        self.spec_gain = nn.Parameter(torch.tensor(6.0))
        self.spec_thresh = nn.Parameter(torch.tensor(1.15))
        self.spec_chroma_weight = nn.Parameter(torch.tensor(1.2))

        # Two-scale Riesz-like quadrature filter banks (even zero-mean bandpass + odd x/y Scharr)
        even_k = torch.tensor(
            [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32
        ) / 4.0
        odd_x = torch.tensor(
            [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=torch.float32
        ) / 16.0
        odd_y = odd_x.t().contiguous()
        quad_bank = torch.stack([even_k, odd_x, odd_y], dim=0).unsqueeze(1)  # (3, 1, 3, 3)

        self.quad_s1 = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=False)
        self.quad_s2 = nn.Conv2d(1, 3, kernel_size=3, padding=2, dilation=2, bias=False)
        with torch.no_grad():
            self.quad_s1.weight.copy_(quad_bank)
            self.quad_s2.weight.copy_(quad_bank)

    def _compute_phase_features(self, luma: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
        resp = conv(luma)  # (B, 3, H, W): [even, odd_x, odd_y]
        even = resp[:, 0:1]
        ox = resp[:, 1:2]
        oy = resp[:, 2:3]
        energy = torch.sqrt(even * even + ox * ox + oy * oy + 1e-4)
        cos_phi = even / energy
        sin_x = ox / energy
        sin_y = oy / energy
        norm_e = torch.tanh(energy * 2.0)
        return torch.cat([cos_phi, sin_x, sin_y, norm_e], dim=1)

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Adaptive unit illuminant vector e_s (B, 3, 1, 1)
        avg_pool = img.mean(dim=(2, 3))
        max_pool = img.amax(dim=(2, 3))
        delta_e = 0.35 * torch.tanh(self.illum_net(torch.cat([avg_pool, max_pool], dim=1)))
        e_s = self.neutral_white.to(img.dtype) + delta_e.unsqueeze(-1).unsqueeze(-1)
        e_s = F.normalize(e_s, p=2, dim=1, eps=1e-6)

        # Analytical SUV orthogonal specular-free decomposition
        i_par = (img * e_s).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        i_perp = img - i_par * e_s  # (B, 3, H, W), analytically cancels m_s * e_s
        chroma_norm = torch.sqrt((i_perp * i_perp).sum(dim=1, keepdim=True) + 1e-6)

        spec_logits = self.spec_gain * (i_par - self.spec_thresh - self.spec_chroma_weight * chroma_norm)
        spec_mask = torch.sigmoid(spec_logits)

        # Multi-scale contrast & attenuation-invariant monogenic local phase
        luma = img.mean(dim=1, keepdim=True)
        phase_s1 = self._compute_phase_features(luma, self.quad_s1)
        phase_s2 = self._compute_phase_features(luma, self.quad_s2)

        optical_feats = torch.cat([img, i_perp, spec_mask, phase_s1, phase_s2], dim=1)  # 15 channels
        return optical_feats, spec_mask


class OpticalFPNExtractor(nn.Module):
    """DMP-Stem + RepMobile FPN producing appearance, phase-invariant, and specular maps."""

    def __init__(
        self,
        stem_channels: int = 36,
        fpn_channels: Tuple[int, int, int] = (64, 104, 160),
        deploy: bool = False,
    ) -> None:
        super().__init__()
        c4, c8, c16 = fpn_channels
        self.dmp_stem = DichromaticMonogenicStem()
        self.stem = nn.Sequential(
            RepConv2d(15, stem_channels, stride=2, deploy=deploy),
            RepConv2d(stem_channels, c4, stride=2, deploy=deploy),
        )
        self.stage4 = nn.Sequential(
            RepDSBlock(c4, c4, deploy=deploy),
            RepDSBlock(c4, c4, deploy=deploy),
        )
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

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        opt_feats, spec_mask = self.dmp_stem(img)
        s4 = self.stage4(self.stem(opt_feats))
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        f8 = self.fuse8(s8 + F.interpolate(self.lat16_to_8(s16), size=s8.shape[-2:], mode="bilinear", align_corners=False))
        f4 = self.fuse4(s4 + F.interpolate(self.lat8_to_4(f8), size=s4.shape[-2:], mode="bilinear", align_corners=False))
        return f4, f8, s16, spec_mask


class SpecularGatedCostVolume(nn.Module):
    """Builds specular-suppressed 3D correlation volume combining appearance & phase channels."""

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
        self,
        feat_l: torch.Tensor,
        feat_r: torch.Tensor,
        spec_l_q: torch.Tensor,
        spec_r_q: torch.Tensor,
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
                fused = (1.0 - lam_s * spec_diff) * app_sim + lam_p * ph_sim
            elif d >= w:
                fused = torch.zeros((b, 1, h, w), dtype=feat_l.dtype, device=feat_l.device)
            else:
                app_v = ((al[:, :, :, :, d:] * ar[:, :, :, :, :-d]).sum(dim=2) * gw).sum(dim=1, keepdim=True)
                ph_v = (pl[:, :, :, d:] * pr[:, :, :, :-d]).sum(dim=1, keepdim=True)
                sd_v = torch.maximum(spec_l_q[:, :, :, d:], spec_r_q[:, :, :, :-d])
                app_sim = F.pad(app_v, (d, 0, 0, 0), mode="constant", value=0.0)
                ph_sim = F.pad(ph_v, (d, 0, 0, 0), mode="constant", value=0.0)
                spec_diff = F.pad(sd_v, (d, 0, 0, 0), mode="constant", value=1.0)
                fused = (1.0 - lam_s * spec_diff) * app_sim + lam_p * ph_sim
            slices.append(fused)
        return torch.cat(slices, dim=1)


class LeftContextExcitation(nn.Module):
    def __init__(self, feat_ch: int, cost_ch: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(feat_ch, cost_ch, kernel_size=1), nn.Sigmoid())

    def forward(self, cost: torch.Tensor, feat_l: torch.Tensor) -> torch.Tensor:
        return cost * (0.5 + self.gate(feat_l))


class ChannelBoosted2DAggregator(nn.Module):
    """Pure-2D multi-scale channel-boosted RepAggregator."""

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
    """RTD-Head: Front-to-Back Beer-Lambert Cumulative Transmittance Dual-Layer Disparity Readout.

    Marches from largest disparity (nearest plane) to smallest disparity (farthest plane) using a
    single vectorized exclusive cumsum, separating foreground first-hit glass/surface disparity
    from transmitted background disparity with zero extra conv layers.
    """

    def __init__(self, max_disp_quarter: int, extinction_gamma: float = 3.0) -> None:
        super().__init__()
        self.max_disp_quarter = max_disp_quarter
        self.extinction_gamma = extinction_gamma
        self.opacity_bias = nn.Parameter(torch.tensor(-1.5))

        # Near-to-far disparity grid: [D-1, D-2, ..., 0]
        disp_near_to_far = torch.arange(max_disp_quarter - 1, -1, -1, dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("disp_near_to_far", disp_near_to_far, persistent=False)

    def forward(self, cost_logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        orig_dtype = cost_logits.dtype
        # Execute Beer-Lambert log-transmittance cumsum in float32 for AMP FP16 stability
        logits_nf = torch.flip(cost_logits.float(), dims=[1])
        alpha = torch.sigmoid(logits_nf + self.opacity_bias.float())  # (B, D, H, W)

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
        disp_bg = transparency * disp_bg_raw + (1.0 - transparency) * disp_fg
        disp_bg = torch.minimum(disp_bg, disp_fg)

        entropy = -(w_ray_norm * torch.log(w_ray_norm.clamp(min=1e-6))).sum(dim=1, keepdim=True)
        stereo_uncertainty = (entropy / math.log(float(self.max_disp_quarter))).clamp(0.0, 1.0)

        return {
            "disp_fg_quarter": disp_fg.to(orig_dtype),
            "disp_bg_quarter": disp_bg.to(orig_dtype),
            "transparency_quarter": transparency.to(orig_dtype),
            "stereo_uncertainty_quarter": stereo_uncertainty.to(orig_dtype),
        }


class ConvexMaskUpsampler(nn.Module):
    """4x learned 3x3 convex mask upsampler."""

    def __init__(self, feat_ch: int, hidden_ch: int = 64, scale: int = 4) -> None:
        super().__init__()
        self.scale = scale
        self.mask_net = nn.Sequential(
            nn.Conv2d(feat_ch + 2, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, 9 * scale * scale, kernel_size=1),
        )

    def forward(
        self, disp_quarter: torch.Tensor, feat_l4: torch.Tensor, aux_map: torch.Tensor
    ) -> torch.Tensor:
        b, _, h, w = disp_quarter.shape
        s = self.scale
        mask = self.mask_net(torch.cat([feat_l4, disp_quarter, aux_map], dim=1))
        mask = F.softmax(mask.view(b, 1, 9, s, s, h, w), dim=2)
        unfolded = F.unfold(disp_quarter * float(s), kernel_size=3, padding=1).view(b, 1, 9, 1, 1, h, w)
        up = (mask * unfolded).sum(dim=2)
        return up.permute(0, 1, 4, 2, 5, 3).contiguous().view(b, 1, h * s, w * s)

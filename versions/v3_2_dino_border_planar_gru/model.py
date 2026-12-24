"""PrismaStereo-V3.2: DINOv2-Distilled, Border-Aware BGPS-v3, Vectorized MP-GRU & Half-Scale Edge-Guided Stereo."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PrismaV32Config
from .modules import (
    AsymmetricMonocularNormalHeadV31,
    BoundaryAnchoredPlanarScanV3,
    ChannelBoosted2DAggregatorV31,
    CrossViewEpipolarPhaseAttention,
    DualModeRayTransmittanceHead,
    HalfScaleEdgeUpsampler,
    MultiScaleDistillAdapters,
    OpticalFPNExtractorV32,
    RepConv2d,
    SpecularGatedCostVolumeV32,
    TileGridWLSAlign,
    VectorizedMirrorProtectedSubpixelGRU,
)


class PrismaStereoV32(nn.Module):
    """Accuracy-first pure-2D stereo pushing past FoundationStereo on BOTH ordinary & mirror/glass benchmarks."""

    def __init__(self, cfg: Optional[PrismaV32Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or PrismaV32Config()
        assert self.cfg.max_disp % 8 == 0, "max_disp must be divisible by 8"
        self.max_disp_quarter = self.cfg.max_disp // 4
        self.max_disp_eighth = self.cfg.max_disp // 8

        c4, c8, c16, c32 = self.cfg.fpn_channels
        self.backbone = OpticalFPNExtractorV32(
            stem_channels=self.cfg.stem_channels,
            fpn_channels=self.cfg.fpn_channels,
            deploy=self.cfg.deploy,
        )
        self.cepa = CrossViewEpipolarPhaseAttention(
            channels=c8,
            num_heads=self.cfg.cepa_heads,
            max_disp_eighth=self.max_disp_eighth,
        )
        self.cost_builder = SpecularGatedCostVolumeV32(
            feat_channels=c4,
            max_disp_quarter=self.max_disp_quarter,
            groups=self.cfg.corr_groups,
            chunk_size=self.cfg.cost_chunk_size,
        )
        self.aggregator = ChannelBoosted2DAggregatorV31(
            max_disp_quarter=self.max_disp_quarter,
            fpn_channels=(c4, c8, c16),
            agg_channels=self.cfg.agg_channels,
            deploy=self.cfg.deploy,
        )
        self.rtd_head = DualModeRayTransmittanceHead(
            max_disp_quarter=self.max_disp_quarter,
            extinction_gamma=self.cfg.extinction_gamma,
        )
        self.mono_normal_head = AsymmetricMonocularNormalHeadV31(
            c8=c8,
            c16=c16,
            c32=c32,
            hidden=self.cfg.mono_hidden,
            deploy=self.cfg.deploy,
        )
        self.wls_align = TileGridWLSAlign(
            ridge_s=self.cfg.wls_ridge_s,
            ridge_t=self.cfg.wls_ridge_t,
            grid_size=4,
        )
        self.bgps = BoundaryAnchoredPlanarScanV3(
            max_disp_eighth=float(self.max_disp_eighth),
            ref_scan_len=self.cfg.ref_scan_len,
        )
        self.mp_gru = VectorizedMirrorProtectedSubpixelGRU(
            feat_ch=c4,
            agg_ch=self.cfg.agg_channels[0],
            corr_dim=self.cfg.corr_dim,
            corr_groups=self.cfg.corr_groups,
            gru_hidden=self.cfg.gru_hidden,
            gru_iters=self.cfg.gru_iters,
            lookup_radius=self.cfg.lookup_radius,
            deploy=self.cfg.deploy,
        )
        self.upsampler = HalfScaleEdgeUpsampler(
            feat4_ch=c4,
            stem2_ch=self.cfg.stem_channels,
            refine_ch=self.cfg.half_refine_channels,
            hidden_ch=self.cfg.upsample_hidden,
            deploy=self.cfg.deploy,
        )
        # Zero-inference-cost training-only DINOv2 + DPT feature distillation adapters (dropped at deploy)
        self.distill_adapters: Optional[MultiScaleDistillAdapters] = (
            None
            if self.cfg.deploy
            else MultiScaleDistillAdapters(
                c8=c8,
                c16=c16,
                c32=c32,
                dpt_dim=self.cfg.teacher_dpt_dim,
                dino_dim=self.cfg.teacher_dino_dim,
            )
        )
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _to_unit_rgb(self, img: torch.Tensor) -> torch.Tensor:
        if self.cfg.input_range == "0_1":
            return img
        if self.cfg.input_range == "0_255":
            return img / 255.0
        if self.cfg.input_range == "imagenet":
            return (img * self.imagenet_std.to(img.dtype) + self.imagenet_mean.to(img.dtype)).clamp(0.0, 1.0)
        raise ValueError(f"Unsupported input_range: {self.cfg.input_range}")

    def switch_to_deploy(self) -> "PrismaStereoV32":
        for module in self.modules():
            if isinstance(module, RepConv2d):
                module.switch_to_deploy()
        # Strip training-only DINOv2/DPT distillation adapters completely for zero deploy cost
        self.distill_adapters = None
        self.cfg.deploy = True
        return self

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> Dict[str, torch.Tensor]:
        left = self._to_unit_rgb(left)
        right = self._to_unit_rgb(right)

        orig_h, orig_w = left.shape[-2:]
        div = self.cfg.pad_divisor
        pad_h = (div - orig_h % div) % div
        pad_w = (div - orig_w % div) % div
        if pad_h > 0 or pad_w > 0:
            left = F.pad(left, (0, pad_w, pad_h, 0), mode="replicate")
            right = F.pad(right, (0, pad_w, pad_h, 0), mode="replicate")

        sl2, sl4, fl8_raw, fl16, fl32, spec_l, phase_l = self.backbone.encode_pyramid(left)
        _, sr4, fr8, _, _, spec_r, phase_r = self.backbone.encode_pyramid(right)

        # 1/8 Cross-View Epipolar Phase Attention
        phase_l_8 = F.avg_pool2d(phase_l, kernel_size=8, stride=8)
        phase_r_8 = F.avg_pool2d(phase_r, kernel_size=8, stride=8)
        spec_r_8 = F.avg_pool2d(spec_r, kernel_size=8, stride=8)
        fl8 = self.cepa(fl8_raw, fr8, phase_l_8, phase_r_8, spec_r_8)

        fl4 = self.backbone.fuse_to_quarter(sl4, fl8)
        fr4 = self.backbone.fuse_to_quarter(sr4, fr8)

        spec_l_q = F.avg_pool2d(spec_l, kernel_size=4, stride=4)
        spec_r_q = F.avg_pool2d(spec_r, kernel_size=4, stride=4)

        raw_cost = self.cost_builder(fl4, fr4, spec_l_q, spec_r_q)
        cost_logits, agg_feat4 = self.aggregator(raw_cost, fl4, fl8, fl16)
        rtd_out = self.rtd_head(cost_logits)

        disp_soft_q = rtd_out["disp_soft_quarter"]
        disp_beer_fg_q = rtd_out["disp_beer_fg_quarter"]
        disp_bg_q = rtd_out["disp_bg_quarter"]
        trans_q = rtd_out["transparency_quarter"]
        unc_q = rtd_out["stereo_uncertainty_quarter"]
        cost_prob_q = rtd_out["cost_prob_quarter"]

        # Asymmetric left-view structural prior + normal + ToM + supervised discontinuity edge (1/8)
        mono_out = self.mono_normal_head(fl8_raw, fl16, fl32)
        normal_8 = mono_out["surface_normal"]
        mono_rel_8 = mono_out["mono_disp_rel"]
        tom_logits_8 = mono_out["tom_logits"]
        p_tom_8 = mono_out["p_tom"]
        p_trans_8 = mono_out["p_trans"]
        p_mirror_8 = mono_out["p_mirror"]
        edge_logits_8 = mono_out["edge_logits"]
        edge_prob_8 = mono_out["edge_prob"]

        # Dual-mode foreground disparity (zero bias on ordinary scenes, Beer-Lambert on transparent glass)
        p_trans_q = F.interpolate(p_trans_8, size=disp_soft_q.shape[-2:], mode="bilinear", align_corners=False)
        trans_blend = (trans_q * p_trans_q).clamp(0.0, 1.0)
        disp_fg_q = (1.0 - trans_blend) * disp_soft_q + trans_blend * disp_beer_fg_q

        # 1/8 tile-grid WLS alignment & Border-Aware Homogeneous Planar Scan (BGPS-v3)
        disp_fg_8 = F.avg_pool2d(disp_fg_q, kernel_size=2, stride=2) * 0.5
        unc_8 = F.avg_pool2d(unc_q, kernel_size=2, stride=2)
        spec_8 = F.avg_pool2d(spec_l_q, kernel_size=2, stride=2)

        anchor_w = (1.0 - p_tom_8) * torch.exp(-2.0 * unc_8) * (1.0 - spec_8) + 1e-3
        disp_mono_aligned_8 = self.wls_align(mono_rel_8, disp_fg_8, anchor_w, float(self.max_disp_eighth))

        bgps_out = self.bgps(
            disp_fg_8=disp_fg_8,
            disp_mono_aligned=disp_mono_aligned_8,
            normal_8=normal_8,
            p_tom=p_tom_8,
            edge_prob=edge_prob_8,
            stereo_unc_8=unc_8,
            spec_8=spec_8,
            anchor_w=anchor_w,
        )
        disp_planar_8 = bgps_out["disp_planar_8"]
        disp_scan_8 = bgps_out["disp_scan_8"]
        replace_alpha_8 = bgps_out["replace_alpha_8"]

        # Lambertian-Bypass 1/4 Initialization
        q_hw = disp_fg_q.shape[-2:]
        disp_planar_q = F.interpolate(disp_planar_8 * 2.0, size=q_hw, mode="bilinear", align_corners=False)
        replace_alpha_q = F.interpolate(replace_alpha_8, size=q_hw, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        disp_init_q = ((1.0 - replace_alpha_q) * disp_fg_q + replace_alpha_q * disp_planar_q).clamp(
            0.0, float(self.max_disp_quarter)
        )

        normal_q = F.normalize(
            F.interpolate(normal_8, size=q_hw, mode="bilinear", align_corners=False), p=2, dim=1, eps=1e-6
        )
        p_tom_q = F.interpolate(p_tom_8, size=q_hw, mode="bilinear", align_corners=False)
        p_mirror_q = F.interpolate(p_mirror_8, size=q_hw, mode="bilinear", align_corners=False)

        # 4-step Vectorized Mirror-Protected Sub-Pixel Correlation GRU at 1/4 scale
        disp_steps_q = self.mp_gru(
            fl4=fl4,
            fr4=fr4,
            agg_feat4=agg_feat4,
            cost_prob_q=cost_prob_q,
            disp_init_q=disp_init_q,
            disp_planar_q=disp_planar_q,
            normal_q=normal_q,
            p_tom_q=p_tom_q,
            p_mirror_q=p_mirror_q,
            unc_q=unc_q,
            trans_q=trans_q,
            max_disp_q=float(self.max_disp_quarter),
        )

        # 2-Stage 1/4 -> 1/2 (edge-guided refinement) -> 1/1 convex upsampling
        max_d_f = float(self.cfg.max_disp)
        disp_full_pad, disp_half_pad = self.upsampler(
            disp_steps_q[-1], fl4, sl2, trans_q, p_tom_q, p_mirror_q, max_d_f
        )
        if pad_h > 0 or pad_w > 0:
            disp_full = disp_full_pad[:, :, pad_h:, :orig_w]
        else:
            disp_full = disp_full_pad

        if self.training:
            up_steps: List[torch.Tensor] = []
            for d_step_q in disp_steps_q[:-1]:
                d_up = self.upsampler.upsample_coarse_step(d_step_q, fl4, trans_q, p_tom_q).clamp(0.0, max_d_f)
                if pad_h > 0 or pad_w > 0:
                    d_up = d_up[:, :, pad_h:, :orig_w]
                up_steps.append(d_up)
            up_steps.append(disp_full)
            disp_steps_full = torch.stack(up_steps, dim=1)  # (B, K, 1, H, W)
        else:
            disp_steps_full = disp_full.unsqueeze(1)

        disp_bg_full = F.interpolate(disp_bg_q * 4.0, size=left.shape[-2:], mode="bilinear", align_corners=False)
        transparency_full = F.interpolate(trans_q, size=left.shape[-2:], mode="bilinear", align_corners=False)
        if pad_h > 0 or pad_w > 0:
            disp_bg_full = disp_bg_full[:, :, pad_h:, :orig_w]
            transparency_full = transparency_full[:, :, pad_h:, :orig_w]
            spec_l = spec_l[:, :, pad_h:, :orig_w]
        disp_bg_full = torch.minimum(disp_bg_full.clamp(0.0, max_d_f), disp_full)

        out: Dict[str, torch.Tensor] = {
            "disp": disp_full,
            "disp_steps": disp_steps_full,
            "disp_half": disp_half_pad,
            "disp_soft_quarter": disp_soft_q * 4.0,
            "disp_fg_quarter": disp_fg_q * 4.0,
            "disp_planar": disp_planar_8 * 8.0,
            "disp_scan": disp_scan_8 * 8.0,
            "disp_mono_aligned": disp_mono_aligned_8 * 8.0,
            "disp_bg": disp_bg_full,
            "transparency": transparency_full,
            "specular_mask": spec_l,
            "stereo_uncertainty": unc_q,
            "surface_normal": normal_8,
            "tom_logits": tom_logits_8,
            "edge_logits": edge_logits_8,
            "edge_prob": edge_prob_8,
            "cost_logits": cost_logits,
        }
        # Only compute distillation adapter projections during training (never at eval/deploy!)
        if self.training and self.distill_adapters is not None:
            out.update(self.distill_adapters(fl8_raw, fl16, fl32))
        return out


def build_model(cfg: Optional[PrismaV32Config] = None) -> PrismaStereoV32:
    return PrismaStereoV32(cfg=cfg)

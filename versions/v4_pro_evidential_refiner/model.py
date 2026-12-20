"""PrismaStereo-V4-Pro: High-Precision Edge-Pro Non-Lambertian Stereo with CEPA & Evidential NIG Refiner."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PrismaV4Config
from .modules import (
    AsymmetricMonocularNormalHead,
    BoundaryAnchoredPlanarScan,
    ChannelBoosted2DAggregator,
    ClosedFormWLSAlign,
    ConvexMaskUpsampler,
    CrossViewEpipolarPhaseAttention,
    EvidentialNormalLookupRefiner,
    OpticalFPNExtractor,
    RayTransmittanceDisparityHead,
    RepConv2d,
    SpecularGatedCostVolume,
)


class PrismaStereoV4Pro(nn.Module):
    """High-precision edge-pro variant adding 1/8 CEPA Epipolar Attention + 1-Step NIG Evidential Refiner."""

    def __init__(self, cfg: Optional[PrismaV4Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or PrismaV4Config()
        assert self.cfg.max_disp % 8 == 0, "max_disp must be divisible by 8"
        self.max_disp_quarter = self.cfg.max_disp // 4
        self.max_disp_eighth = self.cfg.max_disp // 8

        self.backbone = OpticalFPNExtractor(
            stem_channels=self.cfg.stem_channels,
            fpn_channels=self.cfg.fpn_channels,
            deploy=self.cfg.deploy,
        )
        self.cepa = CrossViewEpipolarPhaseAttention(
            channels=self.cfg.fpn_channels[1],
            num_heads=self.cfg.cepa_heads,
            max_disp_eighth=self.max_disp_eighth,
        )
        self.cost_builder = SpecularGatedCostVolume(
            feat_channels=self.cfg.fpn_channels[0],
            max_disp_quarter=self.max_disp_quarter,
            groups=self.cfg.corr_groups,
        )
        self.aggregator = ChannelBoosted2DAggregator(
            max_disp_quarter=self.max_disp_quarter,
            fpn_channels=self.cfg.fpn_channels,
            agg_channels=self.cfg.agg_channels,
            deploy=self.cfg.deploy,
        )
        self.rtd_head = RayTransmittanceDisparityHead(
            max_disp_quarter=self.max_disp_quarter,
            extinction_gamma=self.cfg.extinction_gamma,
        )
        self.mono_normal_head = AsymmetricMonocularNormalHead(
            c8=self.cfg.fpn_channels[1],
            c16=self.cfg.fpn_channels[2],
            hidden=self.cfg.mono_hidden,
            deploy=self.cfg.deploy,
        )
        self.wls_align = ClosedFormWLSAlign(
            ridge_s=self.cfg.wls_ridge_s,
            ridge_t=self.cfg.wls_ridge_t,
        )
        self.bgps = BoundaryAnchoredPlanarScan(
            max_disp_eighth=float(self.max_disp_eighth),
            ref_scan_len=self.cfg.ref_scan_len,
        )
        self.evidential_refiner = EvidentialNormalLookupRefiner(
            feat_ch=self.cfg.fpn_channels[0],
            hidden_ch=self.cfg.refine_hidden,
            radius=self.cfg.lookup_radius,
            deploy=self.cfg.deploy,
        )
        self.upsampler = ConvexMaskUpsampler(
            feat_ch=self.cfg.fpn_channels[0],
            hidden_ch=self.cfg.upsample_hidden,
            scale=4,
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

    def switch_to_deploy(self) -> "PrismaStereoV4Pro":
        for module in self.modules():
            if isinstance(module, RepConv2d):
                module.switch_to_deploy()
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

        sl4, fl8_raw, fl16, spec_l, phase_l = self.backbone.encode_pyramid(left)
        sr4, fr8, _, spec_r, phase_r = self.backbone.encode_pyramid(right)

        # Cross-View Epipolar Phase Attention at 1/8 scale
        phase_l_8 = F.avg_pool2d(phase_l, kernel_size=8, stride=8)
        phase_r_8 = F.avg_pool2d(phase_r, kernel_size=8, stride=8)
        spec_r_8 = F.avg_pool2d(spec_r, kernel_size=8, stride=8)
        fl8 = self.cepa(fl8_raw, fr8, phase_l_8, phase_r_8, spec_r_8)

        # Complete FPN fusion to 1/4 scale with CEPA-enhanced left features
        fl4 = self.backbone.fuse_to_quarter(sl4, fl8)
        fr4 = self.backbone.fuse_to_quarter(sr4, fr8)

        spec_l_q = F.avg_pool2d(spec_l, kernel_size=4, stride=4)
        spec_r_q = F.avg_pool2d(spec_r, kernel_size=4, stride=4)

        raw_cost = self.cost_builder(fl4, fr4, spec_l_q, spec_r_q)
        cost_logits = self.aggregator(raw_cost, fl4, fl8, fl16)
        rtd_out = self.rtd_head(cost_logits)

        disp_fg_q = rtd_out["disp_fg_quarter"]
        disp_bg_q = rtd_out["disp_bg_quarter"]
        trans_q = rtd_out["transparency_quarter"]
        unc_q = rtd_out["stereo_uncertainty_quarter"]

        mono_out = self.mono_normal_head(fl8, fl16)
        normal_8 = mono_out["surface_normal"]
        mono_rel_8 = mono_out["mono_disp_rel"]
        tom_logits_8 = mono_out["tom_logits"]
        p_tom_8 = mono_out["p_tom"]
        edge_prob_8 = mono_out["edge_prob"]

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

        disp_planar_q = F.interpolate(disp_planar_8 * 2.0, size=disp_fg_q.shape[-2:], mode="bilinear", align_corners=False)
        normal_q = F.normalize(
            F.interpolate(normal_8, size=disp_fg_q.shape[-2:], mode="bilinear", align_corners=False), p=2, dim=1, eps=1e-6
        )
        p_tom_q = F.interpolate(p_tom_8, size=disp_fg_q.shape[-2:], mode="bilinear", align_corners=False)

        # 1-Step Normal-Guided Local Lookup + Evidential NIG Refinement
        nig_out = self.evidential_refiner(
            fl4=fl4,
            fr4=fr4,
            disp_fg_q=disp_fg_q,
            disp_planar_q=disp_planar_q,
            normal_q=normal_q,
            p_tom_q=p_tom_q,
            unc_q=unc_q,
            trans_q=trans_q,
            max_disp_q=float(self.max_disp_quarter),
        )

        disp_full = self.upsampler(nig_out["disp_refined_q"], fl4, trans_q, p_tom_q).clamp(
            0.0, float(self.cfg.max_disp)
        )
        disp_bg_full = F.interpolate(disp_bg_q * 4.0, size=left.shape[-2:], mode="bilinear", align_corners=False)
        disp_bg_full = torch.minimum(disp_bg_full.clamp(0.0, float(self.cfg.max_disp)), disp_full)
        transparency_full = F.interpolate(trans_q, size=left.shape[-2:], mode="bilinear", align_corners=False)

        if pad_h > 0 or pad_w > 0:
            disp_full = disp_full[:, :, pad_h:, :orig_w]
            disp_bg_full = disp_bg_full[:, :, pad_h:, :orig_w]
            transparency_full = transparency_full[:, :, pad_h:, :orig_w]
            spec_l = spec_l[:, :, pad_h:, :orig_w]

        return {
            "disp": disp_full,
            "disp_fg_quarter": disp_fg_q * 4.0,
            "disp_planar": disp_planar_8 * 8.0,
            "disp_mono_aligned": disp_mono_aligned_8 * 8.0,
            "disp_bg": disp_bg_full,
            "transparency": transparency_full,
            "specular_mask": spec_l,
            "stereo_uncertainty": unc_q,
            "surface_normal": normal_8,
            "tom_logits": tom_logits_8,
            "edge_prob": edge_prob_8,
            "cost_logits": cost_logits,
            "nig_gamma": nig_out["nig_gamma"],
            "nig_nu": nig_out["nig_nu"],
            "nig_alpha": nig_out["nig_alpha"],
            "nig_beta": nig_out["nig_beta"],
            "uncertainty_aleatoric": nig_out["uncertainty_aleatoric"],
            "uncertainty_epistemic": nig_out["uncertainty_epistemic"],
        }


def build_model(cfg: Optional[PrismaV4Config] = None) -> PrismaStereoV4Pro:
    return PrismaStereoV4Pro(cfg=cfg)

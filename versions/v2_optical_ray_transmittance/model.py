"""PrismaStereo-V2: DMP-Stem + Specular-Gated 3D Cost Volume + RTD-Head Dual-Layer Stereo."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PrismaV2Config
from .modules import (
    ChannelBoosted2DAggregator,
    ConvexMaskUpsampler,
    OpticalFPNExtractor,
    RayTransmittanceDisparityHead,
    RepConv2d,
    SpecularGatedCostVolume,
)


class PrismaStereoV2(nn.Module):
    """Targets specular highlights and transparent dual-layer scenes at high edge FPS."""

    def __init__(self, cfg: Optional[PrismaV2Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or PrismaV2Config()
        assert self.cfg.max_disp % 4 == 0, "max_disp must be divisible by 4"
        self.max_disp_quarter = self.cfg.max_disp // 4

        self.backbone = OpticalFPNExtractor(
            stem_channels=self.cfg.stem_channels,
            fpn_channels=self.cfg.fpn_channels,
            deploy=self.cfg.deploy,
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

    def switch_to_deploy(self) -> "PrismaStereoV2":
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

        fl4, fl8, fl16, spec_l = self.backbone(left)
        fr4, _, _, spec_r = self.backbone(right)

        spec_l_q = F.avg_pool2d(spec_l, kernel_size=4, stride=4)
        spec_r_q = F.avg_pool2d(spec_r, kernel_size=4, stride=4)

        raw_cost = self.cost_builder(fl4, fr4, spec_l_q, spec_r_q)
        cost_logits = self.aggregator(raw_cost, fl4, fl8, fl16)
        rtd_out = self.rtd_head(cost_logits)

        disp_fg_q = rtd_out["disp_fg_quarter"]
        disp_bg_q = rtd_out["disp_bg_quarter"]
        trans_q = rtd_out["transparency_quarter"]
        unc_q = rtd_out["stereo_uncertainty_quarter"]

        disp_full = self.upsampler(disp_fg_q, fl4, trans_q).clamp(0.0, float(self.cfg.max_disp))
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
            "disp_bg": disp_bg_full,
            "transparency": transparency_full,
            "specular_mask": spec_l,
            "stereo_uncertainty": unc_q,
            "cost_logits": cost_logits,
        }


def build_model(cfg: Optional[PrismaV2Config] = None) -> PrismaStereoV2:
    return PrismaStereoV2(cfg=cfg)

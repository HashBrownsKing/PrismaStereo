"""PrismaStereo-V1: Ultra-Light RepMobile + Channel-Boosted 2D Stereo Matching Baseline."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PrismaV1Config
from .modules import (
    ChannelBoosted2DAggregator,
    ConvexMaskUpsampler,
    FPNFeatureExtractor,
    GroupNormCorrelationVolume,
    RepConv2d,
)


class PrismaStereoV1(nn.Module):
    """Edge baseline stereo network: zero Conv3d, zero ConvGRU, lossless RepConv deploy fusion."""

    def __init__(self, cfg: Optional[PrismaV1Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or PrismaV1Config()
        assert self.cfg.max_disp % 4 == 0, "max_disp must be divisible by 4"
        self.max_disp_quarter = self.cfg.max_disp // 4

        self.backbone = FPNFeatureExtractor(
            in_channels=3,
            stem_channels=self.cfg.stem_channels,
            fpn_channels=self.cfg.fpn_channels,
            deploy=self.cfg.deploy,
        )
        self.cost_builder = GroupNormCorrelationVolume(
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
        self.upsampler = ConvexMaskUpsampler(
            feat_ch=self.cfg.fpn_channels[0],
            hidden_ch=self.cfg.upsample_hidden,
            scale=4,
        )
        disp_bins = torch.arange(self.max_disp_quarter, dtype=torch.float32).view(1, -1, 1, 1)
        self.register_buffer("disp_bins", disp_bins, persistent=False)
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

    def switch_to_deploy(self) -> "PrismaStereoV1":
        """Algebraically fuse all multi-branch RepConv2d blocks into single 3x3 Conv2d layers."""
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

        fl4, fl8, fl16 = self.backbone(left)
        fr4, _, _ = self.backbone(right)

        raw_cost = self.cost_builder(fl4, fr4)
        cost_logits = self.aggregator(raw_cost, fl4, fl8, fl16)
        prob = F.softmax(cost_logits.float(), dim=1)
        disp_quarter = (prob * self.disp_bins.float()).sum(dim=1, keepdim=True).to(cost_logits.dtype)
        disp_full = self.upsampler(disp_quarter, fl4).clamp(0.0, float(self.cfg.max_disp))

        if pad_h > 0 or pad_w > 0:
            disp_full = disp_full[:, :, pad_h:, :orig_w]

        return {
            "disp": disp_full,
            "disp_fg_quarter": disp_quarter * 4.0,
            "cost_logits": cost_logits,
        }


def build_model(cfg: Optional[PrismaV1Config] = None) -> PrismaStereoV1:
    return PrismaStereoV1(cfg=cfg)

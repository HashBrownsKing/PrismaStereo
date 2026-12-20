"""Configuration dataclass for PrismaStereo-V2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PrismaV2Config:
    """Hyperparameters for PrismaStereo-V2 (~1.4M params, DMP-Stem + Specular-Gated CV + RTD-Head)."""

    max_disp: int = 192
    train_crop_size: Tuple[int, int] = (320, 736)  # Standard stereo training crop
    pad_divisor: int = 16
    input_range: str = "0_1"  # "0_1" | "0_255" | "imagenet"
    stem_channels: int = 40
    fpn_channels: Tuple[int, int, int] = (72, 112, 176)  # 1/4, 1/8, 1/16
    agg_channels: Tuple[int, int, int] = (88, 144, 208)  # 1/4, 1/8, 1/16 cost aggregation
    corr_groups: int = 8
    upsample_hidden: int = 64
    extinction_gamma: float = 3.0  # Beer-Lambert high-extinction first-surface probe factor
    deploy: bool = False

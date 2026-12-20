"""Configuration dataclass for PrismaStereo-V1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PrismaV1Config:
    """Hyperparameters for PrismaStereo-V1 (~1.0M params, pure 2D RepConv edge baseline)."""

    max_disp: int = 192
    train_crop_size: Tuple[int, int] = (320, 736)  # Standard stereo training crop
    pad_divisor: int = 16
    input_range: str = "0_1"  # "0_1" | "0_255" | "imagenet"
    stem_channels: int = 32
    fpn_channels: Tuple[int, int, int] = (64, 96, 144)  # 1/4, 1/8, 1/16
    agg_channels: Tuple[int, int, int] = (72, 112, 160)  # 1/4, 1/8, 1/16 cost aggregation
    corr_groups: int = 8
    upsample_hidden: int = 64
    deploy: bool = False

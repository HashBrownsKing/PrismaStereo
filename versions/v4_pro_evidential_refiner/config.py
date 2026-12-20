"""Configuration dataclass for PrismaStereo-V4-Pro."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PrismaV4Config:
    """Hyperparameters for PrismaStereo-V4-Pro (~3.6M params, high-precision edge-pro variant)."""

    max_disp: int = 192
    train_crop_size: Tuple[int, int] = (320, 736)  # Standard stereo training crop
    pad_divisor: int = 16
    input_range: str = "0_1"  # "0_1" | "0_255" | "imagenet"
    ref_scan_len: float = 64.0  # Reference 1/8 scan length for resolution-invariant BGPS decay
    stem_channels: int = 48
    fpn_channels: Tuple[int, int, int] = (96, 160, 240)  # 1/4, 1/8, 1/16
    agg_channels: Tuple[int, int, int] = (112, 192, 272)  # 1/4, 1/8, 1/16
    cepa_heads: int = 4
    mono_hidden: int = 160
    refine_hidden: int = 112
    lookup_radius: int = 4  # 9 disparity offsets [-4..+4]
    corr_groups: int = 8
    upsample_hidden: int = 80
    extinction_gamma: float = 3.0
    wls_ridge_s: float = 1e-2
    wls_ridge_t: float = 1e-2
    deploy: bool = False

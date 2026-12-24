"""Configuration dataclass for PrismaStereo-V3.2 (DINOv2-Distilled, Border-Aware BGPS-v3 & Half-Scale Edge-Guided Stereo)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PrismaV32Config:
    """Hyperparameters for PrismaStereo-V3.2 (~4.65M deploy params, pure 2D ops, zero-cost DINOv2+DPT distillation)."""

    max_disp: int = 192
    train_crop_size: Tuple[int, int] = (320, 736)  # Divisible by 32 (zero pad overhead)
    pad_divisor: int = 32
    input_range: str = "0_1"  # "0_1" | "0_255" | "imagenet"
    ref_scan_len: float = 64.0  # Reference 1/8 scan length for resolution-invariant BGPS-v3 decay
    stem_channels: int = 48
    fpn_channels: Tuple[int, int, int, int] = (96, 144, 192, 240)  # 1/4, 1/8, 1/16, 1/32
    agg_channels: Tuple[int, int, int] = (112, 176, 224)  # 1/4, 1/8, 1/16
    cepa_heads: int = 4
    mono_hidden: int = 144
    gru_hidden: int = 96
    gru_iters: int = 4
    lookup_radius: int = 4
    corr_dim: int = 48
    corr_groups: int = 8
    cost_chunk_size: int = 6
    half_refine_channels: int = 48
    upsample_hidden: int = 64
    teacher_dpt_dim: int = 64
    teacher_dino_dim: int = 384
    extinction_gamma: float = 3.0
    wls_ridge_s: float = 1e-2
    wls_ridge_t: float = 1e-2
    deploy: bool = False

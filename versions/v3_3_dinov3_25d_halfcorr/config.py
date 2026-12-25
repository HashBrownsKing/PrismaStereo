"""Configuration dataclass for PrismaStereo-V3.3 (DINOv3-ConvNeXt + Factorized 2.5D Cost Agg + 1/2-Scale Stereo Corr)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class PrismaV33Config:
    """Hyperparameters for PrismaStereo-V3.3 (~14.4M deploy params, pure-2D/1D edge-friendly ops).

    Combines a pretrained DINOv3 ConvNeXt-Tiny (Stages 0..2, LVD-1689M) semantic branch with a
    DMP-Stem (SUV chroma + multi-scale Riesz local phase) high-frequency optical branch,
    disparity-equivariant Factorized 2.5D cost aggregation, Border-Aware BGPS-v3, Vectorized
    MP-GRU-v2, and explicit 1/2-scale stereo correlation refinement.
    """

    max_disp: int = 192
    train_crop_size: Tuple[int, int] = (320, 736)  # Divisible by 32 (zero pad overhead)
    pad_divisor: int = 32
    input_range: str = "0_1"  # "0_1" | "0_255" | "imagenet"
    ref_scan_len: float = 64.0  # Reference 1/8 scan length for resolution-invariant BGPS-v3 decay

    # Dual-branch backbone: DINOv3 ConvNeXt-Tiny Stages 0..2 (96, 192, 384) + DMP optical stem
    dinov3_dims: Tuple[int, int, int] = (96, 192, 384)
    dinov3_depths: Tuple[int, int, int] = (3, 3, 9)
    stem_channels: int = 48  # 1/2-scale optical stem channels (used by 1/2-scale stereo correlation)
    fpn_channels: Tuple[int, int, int, int] = (96, 128, 144, 160)  # 1/4, 1/8, 1/16, 1/32 fused pyramid

    # 1/8 Cross-View Epipolar Phase Attention
    cepa_heads: int = 4

    # Factorized 2.5D Disparity-Spatial Cost Volume & Aggregator
    cost_groups: int = 8
    cost_chunk_size: int = 6
    agg_vol_ch4: int = 16  # 4D volume channels at 1/4 scale (D=48)
    agg_vol_ch8: int = 24  # 4D volume channels at 1/8 scale (D=24)
    agg_ctx_ch: int = 96  # 2D context channels passed to MP-GRU-v2

    # Asymmetric monocular normal / ToM / edge branch
    mono_hidden: int = 112

    # Vectorized 1/4-scale MP-GRU-v2
    gru_hidden: int = 96
    gru_iters: int = 4
    lookup_radius: int = 4
    corr_dim: int = 48
    corr_groups: int = 8

    # Explicit 1/2-scale stereo correlation lookup + edge-guided convex upsampler
    half_corr_dim: int = 24
    half_corr_groups: int = 4
    half_lookup_radius: int = 2  # 5 offsets {-2, -1, 0, +1, +2} at 1/2 scale (= +-4 full-res px)
    half_refine_channels: int = 48
    upsample_hidden: int = 64

    # Zero-inference-cost training-only multi-scale distillation adapters (supports ViT-L or ViT-S)
    teacher_dpt_dim: int = 256  # 256 for DepthAnything-ViT-L (64 for ViT-S)
    teacher_dino_dim: int = 1024  # 1024 for DINOv2-ViT-L (384 for ViT-S)

    extinction_gamma: float = 3.0
    wls_ridge_s: float = 1e-2
    wls_ridge_t: float = 1e-2
    deploy: bool = False

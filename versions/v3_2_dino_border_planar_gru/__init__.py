"""PrismaStereo-V3.2: DINOv2-Distilled, Border-Aware BGPS-v3, Vectorized MP-GRU & Half-Scale Edge-Guided Stereo."""

from .config import PrismaV32Config
from .losses import PrismaStereoLossV32
from .model import PrismaStereoV32, build_model
from .modules import (
    AsymmetricMonocularNormalHeadV31,
    BoundaryAnchoredPlanarScanV3,
    ChannelBoosted2DAggregatorV31,
    CrossViewEpipolarPhaseAttention,
    DichromaticMonogenicStem,
    DualModeRayTransmittanceHead,
    HalfScaleEdgeUpsampler,
    MultiScaleDistillAdapters,
    MultiScaleStripExcitation,
    OpticalFPNExtractorV32,
    RepConv2d,
    SpecularGatedCostVolumeV32,
    TileGridWLSAlign,
    VectorizedMirrorProtectedSubpixelGRU,
    parallel_associative_scan_1d,
)

__all__ = [
    "PrismaV32Config",
    "PrismaStereoV32",
    "PrismaStereoLossV32",
    "build_model",
    "RepConv2d",
    "DichromaticMonogenicStem",
    "OpticalFPNExtractorV32",
    "MultiScaleDistillAdapters",
    "CrossViewEpipolarPhaseAttention",
    "SpecularGatedCostVolumeV32",
    "MultiScaleStripExcitation",
    "ChannelBoosted2DAggregatorV31",
    "DualModeRayTransmittanceHead",
    "AsymmetricMonocularNormalHeadV31",
    "TileGridWLSAlign",
    "BoundaryAnchoredPlanarScanV3",
    "VectorizedMirrorProtectedSubpixelGRU",
    "HalfScaleEdgeUpsampler",
    "parallel_associative_scan_1d",
]

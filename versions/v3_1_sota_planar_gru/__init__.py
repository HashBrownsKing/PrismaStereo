"""PrismaStereo-V3.1: Ordinary + Non-Lambertian SOTA Planar-GRU Model."""

from .config import PrismaV31Config
from .losses import PrismaStereoLossV31
from .model import PrismaStereoV31, build_model
from .modules import (
    AsymmetricMonocularNormalHeadV31,
    BoundaryAnchoredPlanarScanV2,
    ChannelBoosted2DAggregatorV31,
    ConvexMaskUpsampler,
    CrossViewEpipolarPhaseAttention,
    DichromaticMonogenicStem,
    DualModeRayTransmittanceHead,
    MirrorProtectedSubpixelGRU,
    MultiScaleStripExcitation,
    OpticalFPNExtractorV31,
    RepConv2d,
    SpecularGatedCostVolume,
    TileGridWLSAlign,
    parallel_associative_scan_1d,
)

__all__ = [
    "PrismaV31Config",
    "PrismaStereoV31",
    "PrismaStereoLossV31",
    "build_model",
    "RepConv2d",
    "DichromaticMonogenicStem",
    "OpticalFPNExtractorV31",
    "CrossViewEpipolarPhaseAttention",
    "SpecularGatedCostVolume",
    "MultiScaleStripExcitation",
    "ChannelBoosted2DAggregatorV31",
    "DualModeRayTransmittanceHead",
    "AsymmetricMonocularNormalHeadV31",
    "TileGridWLSAlign",
    "BoundaryAnchoredPlanarScanV2",
    "MirrorProtectedSubpixelGRU",
    "ConvexMaskUpsampler",
    "parallel_associative_scan_1d",
]

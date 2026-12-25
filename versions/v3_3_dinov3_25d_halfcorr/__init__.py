"""PrismaStereo-V3.3: DINOv3-ConvNeXt + Factorized 2.5D Cost Aggregator + 1/2-Scale Stereo Correlation."""

from .config import PrismaV33Config
from .losses import PrismaStereoLossV33
from .model import PrismaStereoV33, build_model
from .modules import (
    AsymmetricMonocularNormalHeadV33,
    BoundaryAnchoredPlanarScanV3,
    DINOv3ConvNeXtTinyTrunc3,
    DINOv3OpticalFPNExtractor,
    Factorized25DCostAggregator,
    GroupedSpecularGatedCostVolume,
    HalfScaleCorrUpsampler,
    MultiScaleDistillAdapters,
    VectorizedMirrorProtectedSubpixelGRU,
)

__all__ = [
    "PrismaV33Config",
    "PrismaStereoV33",
    "PrismaStereoLossV33",
    "DINOv3ConvNeXtTinyTrunc3",
    "DINOv3OpticalFPNExtractor",
    "GroupedSpecularGatedCostVolume",
    "Factorized25DCostAggregator",
    "AsymmetricMonocularNormalHeadV33",
    "BoundaryAnchoredPlanarScanV3",
    "VectorizedMirrorProtectedSubpixelGRU",
    "HalfScaleCorrUpsampler",
    "MultiScaleDistillAdapters",
    "build_model",
]

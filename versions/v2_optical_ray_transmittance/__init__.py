"""PrismaStereo V2: Optical Dichromatic-Phase Invariance + Beer-Lambert Ray-Transmittance Dual-Layer Stereo."""

from .config import PrismaV2Config
from .losses import PrismaStereoLossV2
from .model import PrismaStereoV2, build_model

__all__ = ["PrismaV2Config", "PrismaStereoV2", "PrismaStereoLossV2", "build_model"]

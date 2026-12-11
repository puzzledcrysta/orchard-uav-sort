"""slope_norm: shift-invariant feature scaling, sentinel isolation, and zero-variance guard."""

from .contracts import (
    FeatureStat,
    NormalizationBundle,
    NormalizationConfig,
    NormalizedPlot,
)
from .service import SlopeNormService

__all__ = [
    "FeatureStat",
    "NormalizationBundle",
    "NormalizationConfig",
    "NormalizedPlot",
    "SlopeNormService",
]

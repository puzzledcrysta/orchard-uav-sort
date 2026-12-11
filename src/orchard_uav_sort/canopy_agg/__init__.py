"""canopy_agg: deterministic multi-ridge exact-precision feature and gradient reduction."""

from .contracts import (
    FIXED_SCALE,
    ReducedBatchResult,
    RidgeShardSummary,
    ShardAccumulator,
    ShardFeatureMoment,
)
from .service import CanopyAggService

__all__ = [
    "CanopyAggService",
    "FIXED_SCALE",
    "ReducedBatchResult",
    "RidgeShardSummary",
    "ShardAccumulator",
    "ShardFeatureMoment",
]

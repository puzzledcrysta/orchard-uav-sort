"""Contracts for exact-precision micro-batch and ridge-sharded orchard reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any

FIXED_SCALE: int = 10**12
TICK_QUANT: Decimal = Decimal("0.000000000001")


@dataclass(frozen=True)
class ShardFeatureMoment:
    """Associative shifted moment accumulator for one feature within a shard."""

    feature_name: str
    valid_count: int
    dropout_count: int
    anchor: Decimal
    sum_w: Decimal
    sum_wd: Decimal
    sum_wd2: Decimal


@dataclass(frozen=True)
class RidgeShardSummary:
    """Per-ridge exact summary metrics for cross-ridge drift auditing."""

    ridge_sector: str
    active_count: int
    weight_sum: float
    mean_predicted_score: float
    mean_residual: float
    weighted_loss: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShardAccumulator:
    """Exact integer-tick accumulator invariant to slice boundary, arrival order, and sharding."""

    shard_label: str
    active_count: int
    pad_skipped_count: int
    vetoed_skipped_count: int
    weight_sum_ticks: int
    weighted_loss_ticks: int
    grad_b_ticks: int
    grad_w_ticks: dict[str, int]
    weighted_z_ticks: dict[str, int]
    ridge_buckets: dict[str, tuple[int, int, int, int, int]] = field(default_factory=dict)
    canonical_keys: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ReducedBatchResult:
    """Finalized batch-invariant gradient and feature reduction payload."""

    active_count: int
    pad_skipped_count: int
    vetoed_skipped_count: int
    total_effective_weight: float
    mean_weighted_loss: float
    grad_weights: dict[str, float]
    grad_bias: float
    mean_z_features: dict[str, float]
    ridge_summaries: tuple[RidgeShardSummary, ...]
    canonical_keys: tuple[tuple[str, str], ...]
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("canonical_keys", None)
        return data

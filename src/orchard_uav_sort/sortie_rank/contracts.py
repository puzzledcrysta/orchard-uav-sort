"""Contracts for ranking gradient clipping, weight step decay, and top-K zone sorting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from orchard_uav_sort.canopy_agg import ReducedBatchResult
from orchard_uav_sort.drift_veto import DriftArbitrationReport
from orchard_uav_sort.slope_norm import FeatureStat

EXECUTION_MODES: tuple[str, ...] = (
    "single_plot",
    "micro_batch",
    "full_batch",
    "shuffled",
    "ridge_sharded",
)


@dataclass(frozen=True)
class RankPolicy:
    """Hyperparameters governing post-reduction gradient clipping, decay, and top-K selection."""

    top_k: int = 5
    max_grad_norm: float = 1.0
    lr_decay_rate: float = 0.05
    min_learning_rate: float = 0.002
    l2_weight_decay: float = 0.001
    score_quant_digits: int = 10

    def __post_init__(self) -> None:
        if self.top_k <= 0 or self.max_grad_norm <= 0.0 or self.min_learning_rate <= 0.0:
            raise ValueError("top_k, max_grad_norm, and min_learning_rate must be positive")
        if self.lr_decay_rate < 0.0:
            raise ValueError("lr_decay_rate must be non-negative")


@dataclass(frozen=True)
class GradientClipResult:
    """Outcome of single global L2 norm clipping after full batch reduction."""

    clipped_grad_weights: dict[str, float]
    clipped_grad_bias: float
    raw_l2_norm: float
    clipped_l2_norm: float
    was_clipped: bool
    clip_scale: float


@dataclass(frozen=True)
class RankedSortieZone:
    """Single ranked orchard spraying zone entry in deterministic top-K order."""

    rank: int
    mission_query_id: str
    plot_code: str
    ridge_sector: str
    raw_priority_score: float
    safety_multiplier: float
    final_priority_score: float
    acreage_weight: float
    wind_gust_ms: float
    veto_reason: str

    def canonical_key(self) -> tuple[str, str]:
        return (self.mission_query_id, self.plot_code)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SortieRankingResult:
    """Complete deterministic output of one orchard spraying zone ranking pass."""

    mission_query_id: str
    execution_mode: str
    base_weight_version: int
    next_step_index: int
    effective_learning_rate: float
    clip_result: GradientClipResult
    updated_weights: dict[str, float]
    updated_bias: float
    ranked_zones: tuple[RankedSortieZone, ...]
    top_k_zones: tuple[RankedSortieZone, ...]
    vetoed_plot_codes: tuple[str, ...]
    reduction: ReducedBatchResult
    feature_stats: dict[str, FeatureStat]
    intake_counts: dict[str, int]
    drift_report: DriftArbitrationReport
    ranking_digest: str = field(default="")

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "mission_query_id": self.mission_query_id,
            "execution_mode": self.execution_mode,
            "base_weight_version": self.base_weight_version,
            "next_step_index": self.next_step_index,
            "effective_learning_rate": self.effective_learning_rate,
            "raw_grad_norm": self.clip_result.raw_l2_norm,
            "was_gradient_clipped": self.clip_result.was_clipped,
            "updated_weights": dict(self.updated_weights),
            "updated_bias": self.updated_bias,
            "top_k_zones": [z.to_dict() for z in self.top_k_zones],
            "vetoed_plot_codes": list(self.vetoed_plot_codes),
            "intake_counts": dict(self.intake_counts),
            "reduction_digest": self.reduction.reduction_digest,
            "ranking_digest": self.ranking_digest,
        }

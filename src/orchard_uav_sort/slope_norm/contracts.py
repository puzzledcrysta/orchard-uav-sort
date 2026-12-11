"""Contracts for shift-invariant hillside feature normalization and sentinel handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from orchard_uav_sort.plot_intake import ANEMOMETER_SENTINEL_FLOOR, PlotCandidate


@dataclass(frozen=True)
class NormalizationConfig:
    """Numerical guard parameters for shifted feature standardization."""

    zero_var_floor: float = 1e-6
    clip_z_abs: float = 6.0
    anemometer_sentinel_floor: float = ANEMOMETER_SENTINEL_FLOOR
    decimal_precision: int = 34
    quant_step: str = "0.000000000001"

    def __post_init__(self) -> None:
        if self.zero_var_floor <= 0.0:
            raise ValueError("zero_var_floor must be positive")
        if self.clip_z_abs <= 0.0:
            raise ValueError("clip_z_abs must be positive")


@dataclass(frozen=True)
class FeatureStat:
    """Weighted shift-invariant statistics for a single orchard terrain/weather feature."""

    feature_name: str
    mean: float
    std: float
    anchor_offset: float
    mean_delta: float
    valid_count: int
    valid_weight_sum: float
    dropout_count: int
    is_zero_variance: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "mean": self.mean,
            "std": self.std,
            "anchor_offset": self.anchor_offset,
            "mean_delta": self.mean_delta,
            "valid_count": self.valid_count,
            "valid_weight_sum": self.valid_weight_sum,
            "dropout_count": self.dropout_count,
            "is_zero_variance": self.is_zero_variance,
        }


@dataclass(frozen=True)
class NormalizedPlot:
    """Standardized feature vector for one candidate plot with sanitization audit trail."""

    candidate: PlotCandidate
    z_features: dict[str, float]
    effective_weight: float
    sanitized_fields: tuple[str, ...] = field(default_factory=tuple)
    is_active: bool = True

    def canonical_key(self) -> tuple[str, str]:
        return self.candidate.canonical_key()


@dataclass(frozen=True)
class NormalizationBundle:
    """Combined feature statistics, normalized plots, and active weights from fleet_ckpt."""

    stats: dict[str, FeatureStat]
    normalized_plots: tuple[NormalizedPlot, ...]
    active_weight_version: int
    active_weights: dict[str, float]
    active_bias: float
    active_step_index: int
    active_learning_rate: float

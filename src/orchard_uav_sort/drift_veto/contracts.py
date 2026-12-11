"""Contracts for hillside orchard spray-drift wind-gust safety arbitration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from orchard_uav_sort.plot_intake import ANEMOMETER_SENTINEL_FLOOR


@dataclass(frozen=True)
class WindSafetyPolicy:
    """Thresholds controlling spray-drift down-weighting and hard flight veto."""

    caution_wind_ms: float = 5.5
    max_safe_wind_ms: float = 8.5
    min_humidity_pct: float = 28.0
    max_slope_gust_product: float = 240.0
    min_downweight_factor: float = 0.20
    sensor_dropout_factor: float = 0.50
    quarantine_on_sensor_dropout: bool = False
    anemometer_sentinel_floor: float = ANEMOMETER_SENTINEL_FLOOR
    outlier_mad_sigma: float = 3.5

    def __post_init__(self) -> None:
        if self.caution_wind_ms < 0.0 or self.max_safe_wind_ms <= self.caution_wind_ms:
            raise ValueError("require 0 <= caution_wind_ms < max_safe_wind_ms")
        if not (0.0 < self.min_downweight_factor <= 1.0) or not (0.0 <= self.sensor_dropout_factor <= 1.0):
            raise ValueError("weight multipliers out of valid range")


@dataclass(frozen=True)
class PlotDriftVerdict:
    """Safety evaluation verdict for an individual orchard parcel."""

    mission_query_id: str
    plot_code: str
    ridge_sector: str
    wind_gust_ms: float
    is_vetoed: bool
    is_downweighted: bool
    is_sensor_dropout: bool
    safety_weight_multiplier: float
    drift_risk_index: float
    veto_reason: str

    def canonical_key(self) -> tuple[str, str]:
        return (self.mission_query_id, self.plot_code)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftArbitrationReport:
    """Batch-level spray-drift safety arbitration summary."""

    verdicts: dict[tuple[str, str], PlotDriftVerdict] = field(default_factory=dict)
    vetoed_count: int = 0
    downweighted_count: int = 0
    sensor_dropout_count: int = 0
    max_observed_wind_ms: float = 0.0
    median_wind_ms: float = 0.0
    fleet_flight_clearance: str = "CLEAR"

    def multiplier_for(self, key: tuple[str, str]) -> float:
        verdict = self.verdicts.get(key)
        return 1.0 if verdict is None else verdict.safety_weight_multiplier

    def is_vetoed(self, key: tuple[str, str]) -> bool:
        verdict = self.verdicts.get(key)
        return bool(verdict and verdict.is_vetoed)

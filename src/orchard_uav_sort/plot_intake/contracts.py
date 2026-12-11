"""Contracts for hillside orchard parcel intake, mask tagging, and micro-batch slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "slope_deg",
    "canopy_density_idx",
    "pest_pressure_idx",
    "wind_gust_ms",
    "ferry_distance_m",
    "humidity_pct",
)

ANEMOMETER_SENTINEL_FLOOR: float = -50.0


@dataclass(frozen=True)
class PlotCandidate:
    """Single spraying zone candidate parcel on a hillside orchard ridge."""

    mission_query_id: str
    plot_code: str
    slope_deg: float
    canopy_density_idx: float
    pest_pressure_idx: float
    wind_gust_ms: float
    ferry_distance_m: float
    humidity_pct: float
    priority_score: float
    acreage_weight: float
    is_buffer_pad: bool
    dispatch_ts: int
    ridge_sector: str = "default_ridge"
    # Scheduling inputs. ``None`` means "derive from acreage_weight, ferry_distance_m,
    # and the active SortieCapacityPolicy" so existing callers remain source compatible.
    deadline_ts: int | None = None
    spray_volume_l: float | None = None
    flight_duration_min: float | None = None

    def canonical_key(self) -> tuple[str, str]:
        return (self.mission_query_id, self.plot_code)

    def feature_map(self) -> dict[str, float]:
        return {
            "slope_deg": float(self.slope_deg),
            "canopy_density_idx": float(self.canopy_density_idx),
            "pest_pressure_idx": float(self.pest_pressure_idx),
            "wind_gust_ms": float(self.wind_gust_ms),
            "ferry_distance_m": float(self.ferry_distance_m),
            "humidity_pct": float(self.humidity_pct),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, p: dict[str, Any]) -> PlotCandidate:
        return cls(
            mission_query_id=str(p["mission_query_id"]), plot_code=str(p["plot_code"]),
            ridge_sector=str(p.get("ridge_sector", "default_ridge")),
            slope_deg=float(p["slope_deg"]), canopy_density_idx=float(p["canopy_density_idx"]),
            pest_pressure_idx=float(p["pest_pressure_idx"]), wind_gust_ms=float(p["wind_gust_ms"]),
            ferry_distance_m=float(p["ferry_distance_m"]), humidity_pct=float(p["humidity_pct"]),
            priority_score=float(p.get("priority_score", 0.0)), acreage_weight=float(p.get("acreage_weight", 1.0)),
            is_buffer_pad=bool(p.get("is_buffer_pad", False)), dispatch_ts=int(p.get("dispatch_ts", 0)),
            deadline_ts=None if p.get("deadline_ts") is None else int(p["deadline_ts"]),
            spray_volume_l=None if p.get("spray_volume_l") is None else float(p["spray_volume_l"]),
            flight_duration_min=None if p.get("flight_duration_min") is None else float(p["flight_duration_min"]),
        )


@dataclass(frozen=True)
class IntakeWindow:
    """Temporal cutoff and micro-batch slicing parameters for candidate intake."""

    cutoff_ts: int | None = None
    min_acreage: float = 0.0
    micro_batch_size: int = 4
    include_buffer_slots: bool = False

    def __post_init__(self) -> None:
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if self.min_acreage < 0.0:
            raise ValueError("min_acreage must be non-negative")


@dataclass(frozen=True)
class TaggedPlot:
    """Plot candidate annotated with eligibility status and effective acreage weight."""

    candidate: PlotCandidate
    is_active: bool
    exclusion_reason: str
    effective_weight: float


@dataclass(frozen=True)
class MicroBatchSlice:
    """Single deterministic micro-batch slice of tagged orchard plot records."""

    slice_index: int
    ridge_sector: str
    records: tuple[TaggedPlot, ...]
    active_count: int
    pad_count: int
    future_dropped_count: int


@dataclass(frozen=True)
class IntakeSummary:
    """Aggregated diagnostics produced by PlotIntakeService slicing."""

    total_received: int
    active_count: int
    buffer_pad_count: int
    future_cutoff_count: int
    zero_weight_count: int
    duplicate_dropped_count: int
    slices: tuple[MicroBatchSlice, ...] = field(default_factory=tuple)

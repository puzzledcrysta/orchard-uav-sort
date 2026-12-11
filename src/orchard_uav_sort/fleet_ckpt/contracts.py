"""Contracts and exceptions for SQLite WAL fleet weight versioning and checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    "slope_deg": -0.18,
    "canopy_density_idx": 0.32,
    "pest_pressure_idx": 0.55,
    "wind_gust_ms": -0.24,
    "ferry_distance_m": -0.15,
    "humidity_pct": 0.12,
}


class OptimisticLockError(RuntimeError):
    """Raised when a commit targets a stale active weight version."""


class VersionNotFoundError(KeyError):
    """Raised when a requested weight version does not exist in storage."""


class RollbackIsolationError(RuntimeError):
    """Raised when rollback state validation detects dirty or inconsistent versions."""


class CapacityQuotaError(RuntimeError):
    """Raised when confirming sorties would overrun the shared per-shift volume/duration quota."""

    def __init__(self, message: str, *, shift_id: str = "", declined_sorties: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.shift_id = shift_id
        self.declined_sorties = declined_sorties


@dataclass(frozen=True)
class FleetWeightVersion:
    """Immutable snapshot of a versioned UAV spraying zone ranking weight vector."""

    version: int
    parent_version: int
    weights: dict[str, float]
    bias: float
    step_index: int
    learning_rate: float
    is_active: bool
    mission_query_id: str
    commit_digest: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SortieCheckpoint:
    """Persisted checkpoint metadata linked to a fleet weight version."""

    checkpoint_id: int
    mission_query_id: str
    weight_version: int
    active_plot_count: int
    pre_commit_digest: str
    post_commit_digest: str
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    status: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommitRecord:
    """Idempotent commit audit log entry stored in mission_commit_log."""

    idempotency_key: str
    mission_query_id: str
    expected_version: int
    new_version: int
    reconciliation_digest: str
    status: str
    payload_json: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("payload_json", None)
        return data


@dataclass(frozen=True)
class VetoedPlotRecord:
    """Persisted flight-safety veto record for high-wind-gust or sensor-fault plots."""

    mission_query_id: str
    plot_code: str
    ridge_sector: str
    wind_gust_ms: float
    veto_reason: str
    quarantine_weight: float
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShiftQuotaLedger:
    """Aggregate shift-level capacity consumed by all confirmed sorties, across every team."""

    shift_id: str
    quota_volume_l: float
    quota_duration_min: float
    reserved_volume_l: float
    reserved_duration_min: float
    confirmed_sortie_count: int
    status: str
    updated_at: str

    @property
    def remaining_volume_l(self) -> float:
        return round(max(0.0, self.quota_volume_l - self.reserved_volume_l), 6)

    @property
    def remaining_duration_min(self) -> float:
        return round(max(0.0, self.quota_duration_min - self.reserved_duration_min), 6)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["remaining_volume_l"] = self.remaining_volume_l
        data["remaining_duration_min"] = self.remaining_duration_min
        return data


@dataclass(frozen=True)
class SortieBookingRecord:
    """One confirmed sortie reservation, keyed by a deterministic idempotency key."""

    booking_key: str
    shift_id: str
    team_id: str
    sortie_id: str
    mission_query_id: str
    plot_codes: tuple[str, ...]
    volume_l: float
    duration_min: float
    priority_score: float
    status: str
    accepted_at: str
    rolled_back_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

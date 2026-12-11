"""Contracts for capacity-constrained sortie batching, shift quota, and deadline adjudication."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

TICK_SCALE: int = 1_000_000

#: Deterministic adjudication / rejection reasons surfaced by the scheduler.
DECLINE_WINDOW_CLOSED = "control_window_closed"
DECLINE_DEADLINE_NO_NEXT_SHIFT = "deadline_missed_no_next_shift"
DECLINE_SINGLE_SORTIE = "exceeds_single_sortie_capacity"
DECLINE_SHIFT_VOLUME = "shift_volume_quota_exceeded"
DECLINE_SHIFT_DURATION = "shift_duration_quota_exceeded"
DECLINE_SORTIE_COUNT = "sortie_count_quota_exceeded"


@dataclass(frozen=True)
class SortieCapacityPolicy:
    """Physical aircraft limits plus the aggregate per-shift quota shared by all teams.

    ``shift_volume_quota_l`` / ``shift_duration_quota_min`` default to the的理论 total
    of ``max_sorties_per_shift`` full sorties, which is the额度 that two independently
    confirming teams can jointly exhaust.
    """

    tank_capacity_l: float = 20.0
    endurance_min: float = 25.0
    liters_per_acre: float = 1.2
    minutes_per_acre: float = 0.9
    ferry_speed_m_per_s: float = 8.0
    sortie_overhead_min: float = 2.0
    max_sorties_per_shift: int = 16
    shift_volume_quota_l: float | None = None
    shift_duration_quota_min: float | None = None
    deadline_guard_s: int = 0
    next_shift_gap_s: int = 1800

    def __post_init__(self) -> None:
        if self.tank_capacity_l <= 0.0 or self.endurance_min <= 0.0:
            raise ValueError("tank_capacity_l and endurance_min must be positive")
        if self.max_sorties_per_shift <= 0:
            raise ValueError("max_sorties_per_shift must be positive")
        if self.liters_per_acre < 0.0 or self.minutes_per_acre < 0.0:
            raise ValueError("spray consumption coefficients must be non-negative")
        if self.ferry_speed_m_per_s <= 0.0:
            raise ValueError("ferry_speed_m_per_s must be positive")
        if self.sortie_overhead_min < 0.0 or self.deadline_guard_s < 0 or self.next_shift_gap_s < 0:
            raise ValueError("overhead / guard / next-shift gap must be non-negative")
        if self.shift_volume_quota_l is not None and self.shift_volume_quota_l <= 0.0:
            raise ValueError("shift_volume_quota_l must be positive when set")
        if self.shift_duration_quota_min is not None and self.shift_duration_quota_min <= 0.0:
            raise ValueError("shift_duration_quota_min must be positive when set")

    @property
    def volume_quota_l(self) -> float:
        if self.shift_volume_quota_l is not None:
            return float(self.shift_volume_quota_l)
        return self.tank_capacity_l * self.max_sorties_per_shift

    @property
    def duration_quota_min(self) -> float:
        if self.shift_duration_quota_min is not None:
            return float(self.shift_duration_quota_min)
        return self.endurance_min * self.max_sorties_per_shift

    @property
    def volume_quota_ticks(self) -> int:
        return int(round(self.volume_quota_l * TICK_SCALE))

    @property
    def duration_quota_ticks(self) -> int:
        return int(round(self.duration_quota_min * TICK_SCALE))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["volume_quota_l"] = self.volume_quota_l
        data["duration_quota_min"] = self.duration_quota_min
        return data


@dataclass(frozen=True)
class PlotSortieDemand:
    """Deterministic spray volume and flight duration demanded by one indivisible plot."""

    mission_query_id: str
    plot_code: str
    ridge_sector: str
    rank: int
    final_priority_score: float
    volume_l: float
    duration_min: float
    deadline_ts: int | None
    volume_ticks: int
    duration_ticks: int

    def canonical_key(self) -> tuple[str, str]:
        return (self.mission_query_id, self.plot_code)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_query_id": self.mission_query_id,
            "plot_code": self.plot_code,
            "ridge_sector": self.ridge_sector,
            "rank": self.rank,
            "final_priority_score": self.final_priority_score,
            "volume_l": self.volume_l,
            "duration_min": self.duration_min,
            "deadline_ts": self.deadline_ts,
        }


@dataclass(frozen=True)
class PlannedSortie:
    """One aircraft sortie: an ordered set of plots fitting tank and endurance limits."""

    sortie_index: int
    mission_query_id: str
    ridge_sectors: tuple[str, ...]
    plot_codes: tuple[str, ...]
    total_volume_l: float
    total_duration_min: float
    remaining_volume_l: float
    remaining_duration_min: float
    volume_ticks: int
    duration_ticks: int

    @property
    def sortie_id(self) -> str:
        return f"SORTIE-{self.sortie_index:03d}"

    @property
    def volume_l(self) -> float:
        return self.total_volume_l

    @property
    def duration_min(self) -> float:
        return self.total_duration_min

    @property
    def plot_count(self) -> int:
        return len(self.plot_codes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sortie_index": self.sortie_index,
            "sortie_id": self.sortie_id,
            "mission_query_id": self.mission_query_id,
            "ridge_sectors": list(self.ridge_sectors),
            "plot_codes": list(self.plot_codes),
            "plot_count": self.plot_count,
            "total_volume_l": self.total_volume_l,
            "total_duration_min": self.total_duration_min,
            "remaining_volume_l": self.remaining_volume_l,
            "remaining_duration_min": self.remaining_duration_min,
        }


@dataclass(frozen=True)
class DeclinedPlot:
    """A plot the scheduler cannot accept, with a deterministic adjudication reason."""

    mission_query_id: str
    plot_code: str
    ridge_sector: str
    reason: str
    detail: str
    deadline_ts: int | None
    deadline_at_risk: bool
    final_priority_score: float
    volume_l: float
    duration_min: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SortieSchedule:
    """Deterministic, batch-invariant outcome of one orchard sortie planning pass."""

    shift_id: str
    sorties: tuple[PlannedSortie, ...]
    accepted: tuple[PlotSortieDemand, ...]
    declined: tuple[DeclinedPlot, ...]
    deadline_at_risk_plot_codes: tuple[str, ...]
    total_volume_l: float
    total_duration_min: float
    tank_capacity_l: float
    endurance_min: float
    volume_quota_l: float
    duration_quota_min: float
    max_sorties_per_shift: int
    now_ts: int | None
    schedule_digest: str = field(default="")

    @property
    def accepted_plot_codes(self) -> tuple[str, ...]:
        return tuple(d.plot_code for d in self.accepted)

    @property
    def sortie_count(self) -> int:
        return len(self.sorties)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shift_id": self.shift_id,
            "schedule_digest": self.schedule_digest,
            "sortie_count": self.sortie_count,
            "sorties": [s.to_dict() for s in self.sorties],
            "accepted_plot_codes": list(self.accepted_plot_codes),
            "accepted": [d.to_dict() for d in self.accepted],
            "declined": [d.to_dict() for d in self.declined],
            "declined_plot_codes": [d.plot_code for d in self.declined],
            "deadline_at_risk_plot_codes": list(self.deadline_at_risk_plot_codes),
            "total_volume_l": self.total_volume_l,
            "total_duration_min": self.total_duration_min,
            "tank_capacity_l": self.tank_capacity_l,
            "endurance_min": self.endurance_min,
            "volume_quota_l": self.volume_quota_l,
            "duration_quota_min": self.duration_quota_min,
            "remaining_volume_l": float(f"{max(0.0, self.volume_quota_l - self.total_volume_l):.6f}"),
            "remaining_duration_min": float(f"{max(0.0, self.duration_quota_min - self.total_duration_min):.6f}"),
            "max_sorties_per_shift": self.max_sorties_per_shift,
            "now_ts": self.now_ts,
        }


@dataclass(frozen=True)
class ShiftConfirmationResult:
    """Atomic outcome of confirming one team's planned sorties against the shift ledger."""

    shift_id: str
    team_id: str
    accepted: tuple[Any, ...]
    declined: tuple[Any, ...]
    accepted_volume_l: float
    accepted_duration_min: float
    consumed_volume_l: float
    consumed_duration_min: float
    volume_quota_l: float
    duration_quota_min: float
    remaining_volume_l: float
    remaining_duration_min: float
    accepted_sortie_count: int
    allow_partial: bool

    @property
    def accepted_plot_codes(self) -> tuple[str, ...]:
        return tuple(code for rec in self.accepted for code in rec.plot_codes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shift_id": self.shift_id,
            "team_id": self.team_id,
            "accepted": [r.to_dict() for r in self.accepted],
            "declined": [r.to_dict() for r in self.declined],
            "accepted_plot_codes": list(self.accepted_plot_codes),
            "accepted_volume_l": self.accepted_volume_l,
            "accepted_duration_min": self.accepted_duration_min,
            "consumed_volume_l": self.consumed_volume_l,
            "consumed_duration_min": self.consumed_duration_min,
            "volume_quota_l": self.volume_quota_l,
            "duration_quota_min": self.duration_quota_min,
            "remaining_volume_l": self.remaining_volume_l,
            "remaining_duration_min": self.remaining_duration_min,
            "accepted_sortie_count": self.accepted_sortie_count,
            "allow_partial": self.allow_partial,
        }


@dataclass(frozen=True)
class ScheduleParityReport:
    """Whole-orchard vs shuffled micro-batch scheduling parity verification report."""

    rounds: int
    items_per_round: int
    all_passed: bool
    whole_digest: str = ""
    batched_digest: str = ""
    mismatches: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScheduleBenchReport:
    """Scheduling overhead benchmark: wall time and peak memory versus the ranking baseline."""

    items: int
    batches: int
    baseline_elapsed_ms: float
    scheduled_elapsed_ms: float
    baseline_peak_kb: float
    scheduled_peak_kb: float
    time_ratio: float
    memory_ratio: float
    within_two_x: bool
    parity_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

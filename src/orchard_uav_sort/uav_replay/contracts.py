"""Contracts for 5-mode batch parity fuzzing, rollback replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParityModeSnapshot:
    """Compact digest summary for one execution mode within a parity fuzz round."""

    execution_mode: str
    reduction_digest: str
    ranking_digest: str
    updated_bias: float
    top_plot_codes: tuple[str, ...]
    active_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParityFuzzReport:
    """Verification report across all five execution modes over multiple fuzz rounds."""

    rounds: int
    items_per_round: int
    all_passed: bool
    modes_checked: tuple[str, ...]
    mismatches: tuple[str, ...] = field(default_factory=tuple)
    sample_snapshots: tuple[ParityModeSnapshot, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReplayReport:
    """Fault-injection replay result covering optimistic locks, idempotency, and rollbacks."""

    initial_version: int
    committed_version: int
    rolled_back_to_version: int
    post_rollback_commit_version: int
    stale_write_blocked: bool
    idempotent_replay_verified: bool
    dirty_checkpoint_isolated: bool
    passed: bool
    details: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryBenchReport:
    """Linear-memory tracemalloc benchmark report for streaming micro-batch reductions."""

    items: int
    batches: int
    elapsed_ms: float
    peak_memory_kb: float
    current_memory_kb: float
    bytes_per_item: float
    memory_bounded_ok: bool
    throughput_items_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

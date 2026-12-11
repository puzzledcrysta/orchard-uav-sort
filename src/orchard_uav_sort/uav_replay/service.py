"""5-mode batch parity fuzzer, concurrent rollback dirty-state replay, and tracemalloc benchmark."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import replace
from typing import Sequence

from orchard_uav_sort.canopy_agg import CanopyAggService
from orchard_uav_sort.drift_veto import DriftVetoService, WindSafetyPolicy
from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore, OptimisticLockError
from orchard_uav_sort.plot_intake import (
    IntakeWindow,
    PlotCandidate,
    PlotIntakeService,
    build_synthetic_orchard_mission,
)
from orchard_uav_sort.slope_norm import NormalizationConfig, SlopeNormService
from orchard_uav_sort.sortie_rank import EXECUTION_MODES, RankPolicy, SortieRankService
from orchard_uav_sort.zone_audit import AuditThresholds, ZoneAuditService

from .contracts import MemoryBenchReport, ParityFuzzReport, ParityModeSnapshot, RollbackReplayReport


class UavReplayService:
    """Orchestrates deterministic parity fuzzing, rollback fault replay, and memory benchmarks."""

    def __init__(
        self,
        rank_service: SortieRankService | None = None,
        audit_service: ZoneAuditService | None = None,
    ) -> None:
        self._intake = PlotIntakeService()
        self._drift = DriftVetoService()
        self._norm = SlopeNormService()
        self._agg = CanopyAggService(self._norm)
        self._rank = rank_service or SortieRankService(self._intake, self._drift, self._norm, self._agg)
        self._audit = audit_service or ZoneAuditService()

    def _inject_faults(
        self, candidates: Sequence[PlotCandidate], shift_offset: float, inject_dropout: bool
    ) -> list[PlotCandidate]:
        mutated: list[PlotCandidate] = []
        for idx, item in enumerate(candidates):
            upd = replace(item, ferry_distance_m=item.ferry_distance_m + shift_offset) if shift_offset else item
            if inject_dropout and idx == 2 and not upd.is_buffer_pad:
                upd = replace(upd, wind_gust_ms=-999.0)
            mutated.append(upd)
        return mutated

    def run_five_mode_parity_fuzzer(
        self,
        *,
        rounds: int = 4,
        items_per_round: int = 20,
        base_seed: int = 202611,
        shift_offset: float = 0.0,
        inject_dropout: bool = True,
    ) -> ParityFuzzReport:
        """Verify bit-exact parity across single-plot, micro-batch, full, shuffled, and ridge-sharded runs."""
        mismatches: list[str] = []
        sample_snaps: list[ParityModeSnapshot] = []
        cutoff_ts = 1765200000
        win = IntakeWindow(cutoff_ts=cutoff_ts, micro_batch_size=3)
        rpol, wpol, ncfg = RankPolicy(top_k=6, max_grad_norm=0.75), WindSafetyPolicy(), NormalizationConfig()

        for r_idx in range(max(1, rounds)):
            store = FleetCheckpointStore(":memory:")
            try:
                raw = build_synthetic_orchard_mission(
                    f"FUZZ-R{r_idx + 1:02d}", count=items_per_round, seed=base_seed + r_idx * 37, cutoff_ts=cutoff_ts
                )
                mission = self._inject_faults(raw, shift_offset, inject_dropout)
                base = self._rank.execute_mission_ranking(
                    mission, store, window=win, wind_policy=wpol, norm_config=ncfg, rank_policy=rpol,
                    execution_mode=EXECUTION_MODES[0], shuffle_seed=base_seed + r_idx,
                )
                snaps = [ParityModeSnapshot(
                    EXECUTION_MODES[0], base.reduction.reduction_digest, base.ranking_digest,
                    base.updated_bias, tuple(z.plot_code for z in base.top_k_zones), base.reduction.active_count,
                )]
                for mode in EXECUTION_MODES[1:]:
                    cur = self._rank.execute_mission_ranking(
                        mission, store, window=win, wind_policy=wpol, norm_config=ncfg, rank_policy=rpol,
                        execution_mode=mode, shuffle_seed=base_seed + r_idx * 13 + 7,
                    )
                    snaps.append(ParityModeSnapshot(
                        mode, cur.reduction.reduction_digest, cur.ranking_digest,
                        cur.updated_bias, tuple(z.plot_code for z in cur.top_k_zones), cur.reduction.active_count,
                    ))
                    if cur.reduction.reduction_digest != base.reduction.reduction_digest:
                        mismatches.append(f"round={r_idx + 1} mode={mode} reduction_digest_mismatch")
                    if cur.ranking_digest != base.ranking_digest:
                        mismatches.append(f"round={r_idx + 1} mode={mode} ranking_digest_mismatch")
                    if cur.updated_weights != base.updated_weights or cur.updated_bias != base.updated_bias:
                        mismatches.append(f"round={r_idx + 1} mode={mode} weight_mismatch")
                if r_idx == 0:
                    sample_snaps = snaps
            finally:
                store.close()
        return ParityFuzzReport(
            max(1, rounds), items_per_round, len(mismatches) == 0, EXECUTION_MODES, tuple(mismatches), tuple(sample_snaps)
        )

    def run_rollback_dirty_state_replay(self, db_path: str = ":memory:") -> RollbackReplayReport:
        """Replay idempotent commit, rollback isolation, and stale optimistic-lock rejection."""
        store = FleetCheckpointStore(db_path)
        details: list[str] = []
        try:
            v1 = store.get_active_version()
            cutoff_ts = 1765200000
            win = IntakeWindow(cutoff_ts=cutoff_ts, micro_batch_size=4)
            th = AuditThresholds(max_cross_ridge_score_spread=5.0, max_cross_ridge_residual_spread=5.0, max_veto_ratio=0.80)

            m1 = build_synthetic_orchard_mission("REPLAY-M1", count=12, seed=101, cutoff_ts=cutoff_ts)
            r1 = self._rank.execute_mission_ranking(m1, store, window=win, execution_mode="micro_batch")
            a1 = self._audit.audit_and_commit_mission(r1, store, idempotency_key="replay-k1", expected_version=v1.version, thresholds=th)
            a1_dup = self._audit.audit_and_commit_mission(r1, store, idempotency_key="replay-k1", expected_version=v1.version, thresholds=th)
            idem_ok = bool(a1_dup.replayed_commit and a1_dup.committed_version == a1.committed_version
                           and store.get_active_version().version == a1.committed_version)
            details.append(f"idempotent_replay={idem_ok}")

            m2 = build_synthetic_orchard_mission("REPLAY-M2", count=12, seed=202, cutoff_ts=cutoff_ts)
            r2 = self._rank.execute_mission_ranking(m2, store, window=win, execution_mode="ridge_sharded")
            a2 = self._audit.audit_and_commit_mission(r2, store, idempotency_key="replay-k2", expected_version=a1.committed_version, thresholds=th)
            committed_v = a2.committed_version or v1.version

            restored = store.rollback_to_version(v1.version, reason="fault_replay_rollback", expected_active_version=committed_v)
            dirty_iso = (
                restored.version == v1.version and restored.weights == v1.weights
                and all(cp.status == "ROLLED_BACK" for cp in store.list_checkpoints(limit=20) if cp.weight_version > v1.version)
            )
            details.append(f"dirty_isolated={dirty_iso}")

            stale_blocked = False
            try:
                self._audit.audit_and_commit_mission(r2, store, idempotency_key="replay-stale", expected_version=committed_v, thresholds=th)
            except OptimisticLockError:
                stale_blocked = True
            details.append(f"stale_blocked={stale_blocked}")

            m3 = build_synthetic_orchard_mission("REPLAY-M3", count=12, seed=303, cutoff_ts=cutoff_ts)
            r3 = self._rank.execute_mission_ranking(m3, store, window=win, execution_mode="full_batch")
            a3 = self._audit.audit_and_commit_mission(r3, store, idempotency_key="replay-k3", expected_version=v1.version, thresholds=th)
            post_v = a3.committed_version or 0
            lineage_ok = post_v > committed_v and store.get_version(post_v).parent_version == v1.version and a3.digests_match
            details.append(f"lineage_ok={lineage_ok}")
            return RollbackReplayReport(
                v1.version, committed_v, restored.version, post_v, stale_blocked, idem_ok, dirty_iso,
                bool(idem_ok and dirty_iso and stale_blocked and lineage_ok), tuple(details),
            )
        finally:
            store.close()

    def run_memory_benchmark(self, *, items: int = 600, batches: int = 30, seed: int = 202611) -> MemoryBenchReport:
        """Benchmark streaming micro-batch aggregation throughput and peak tracemalloc footprint."""
        n_items, n_batches = max(10, int(items)), max(1, int(batches))
        batch_size = max(1, (n_items + n_batches - 1) // n_batches)
        cutoff_ts = 1765200000
        store = FleetCheckpointStore(":memory:")
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            mission = build_synthetic_orchard_mission("BENCH-ORCHARD", count=n_items, seed=seed, cutoff_ts=cutoff_ts)
            self._rank.execute_mission_ranking(
                mission, store, window=IntakeWindow(cutoff_ts=cutoff_ts, micro_batch_size=batch_size),
                execution_mode="micro_batch", rank_policy=RankPolicy(top_k=10),
            )
            elapsed = max(1e-6, time.perf_counter() - t0)
            cur_b, peak_b = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
            store.close()
        peak_kb, cur_kb = round(peak_b / 1024.0, 2), round(cur_b / 1024.0, 2)
        bpi = round(peak_b / n_items, 2)
        return MemoryBenchReport(
            n_items, n_batches, round(elapsed * 1000.0, 2), peak_kb, cur_kb, bpi,
            (bpi < 24576.0 and peak_kb < 65536.0), round(n_items / elapsed, 1),
        )

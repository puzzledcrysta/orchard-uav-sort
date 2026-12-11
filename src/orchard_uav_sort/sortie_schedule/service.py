"""Deterministic capacity-constrained sortie planning, quota adjudication, and shift confirmation.

The scheduler is deliberately built as a pure refinement *downstream* of
``sortie_rank``: it consumes the immutable ``RankedSortieZone`` sequence and never
touches the exact-decimal feature reduction. That keeps the five-path bit-parity
contract intact while adding:

* tank / endurance packing into indivisible sorties (a plot is never split);
* a shared per-shift volume & duration quota that two teams cannot jointly overrun;
* deadline adjudication that ranks plots that must fly before the control window
  closes ahead of background work, and reports plots the window cannot save;
* batch invariance: planning a whole orchard in one pass or in arbitrary shuffled
  micro-batches yields an identical accepted list and schedule digest.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore
from orchard_uav_sort.plot_intake import PlotCandidate
from orchard_uav_sort.sortie_rank import RankedSortieZone

from .contracts import (
    DECLINE_DEADLINE_NO_NEXT_SHIFT,
    DECLINE_SHIFT_DURATION,
    DECLINE_SHIFT_VOLUME,
    DECLINE_SINGLE_SORTIE,
    DECLINE_SORTIE_COUNT,
    DeclinedPlot,
    PlannedSortie,
    PlotSortieDemand,
    ScheduleBenchReport,
    ScheduleParityReport,
    ShiftConfirmationResult,
    SortieCapacityPolicy,
    SortieSchedule,
)

_EPS = 1e-9


def _ticks(value: float) -> int:
    return int(round(float(value) * 1_000_000))


class SortieScheduleService:
    """Plans, adjudicates, and atomically confirms capacity-constrained sorties."""

    def __init__(self, store: FleetCheckpointStore | None = None) -> None:
        # ``store`` is only used by the convenience confirmation helpers below;
        # planning itself is completely stateless and store-free.
        self._store = store

    # ------------------------------------------------------------------
    # Demand derivation
    # ------------------------------------------------------------------

    def derive_demand(
        self, zone: RankedSortieZone, candidate: PlotCandidate, policy: SortieCapacityPolicy
    ) -> PlotSortieDemand:
        """Derive deterministic spray volume and flight duration for one indivisible plot."""
        acreage = max(0.0, float(candidate.acreage_weight))
        volume = acreage * policy.liters_per_acre
        ferry_min = (2.0 * max(0.0, float(candidate.ferry_distance_m))) / policy.ferry_speed_m_per_s / 60.0
        duration = acreage * policy.minutes_per_acre + ferry_min + policy.sortie_overhead_min
        if candidate.spray_volume_l is not None and math.isfinite(candidate.spray_volume_l):
            volume = max(0.0, float(candidate.spray_volume_l))
        if candidate.flight_duration_min is not None and math.isfinite(candidate.flight_duration_min):
            duration = max(0.0, float(candidate.flight_duration_min))
        volume = round(volume, 6)
        duration = round(duration, 6)
        return PlotSortieDemand(
            mission_query_id=zone.mission_query_id,
            plot_code=zone.plot_code,
            ridge_sector=zone.ridge_sector,
            rank=zone.rank,
            final_priority_score=zone.final_priority_score,
            volume_l=volume,
            duration_min=duration,
            deadline_ts=candidate.deadline_ts,
            volume_ticks=_ticks(volume),
            duration_ticks=_ticks(duration),
        )

    def _candidate_index(self, candidates: Sequence[PlotCandidate]) -> dict[tuple[str, str], PlotCandidate]:
        return {c.canonical_key(): c for c in candidates}

    # ------------------------------------------------------------------
    # Planning (pure, batch-invariant)
    # ------------------------------------------------------------------

    def plan_schedule(
        self,
        ranked: Sequence[RankedSortieZone],
        candidates: Sequence[PlotCandidate],
        policy: SortieCapacityPolicy,
        *,
        shift_id: str = "SHIFT-1",
        now_ts: int | None = None,
    ) -> SortieSchedule:
        """Pack ranked plots into sorties without ever exceeding tank / endurance limits.

        When ``now_ts`` is supplied, plots whose control window closes before the next
        shift are adjudicated ahead of background work. A plot whose window has already
        closed (accounting for ``deadline_guard_s``) or whose demand cannot fit a single
        sortie is declined as ``deadline_missed_no_next_shift`` and surfaced in
        ``deadline_at_risk_plot_codes`` so dispatch can act before the window shuts.
        """
        index = self._candidate_index(candidates)
        declined: list[DeclinedPlot] = []
        at_risk: list[str] = []

        deficit_volume = _ticks(policy.volume_quota_l)
        deficit_duration = _ticks(policy.duration_quota_min)
        sorties: list[PlannedSortie] = []
        accepted: list[PlotSortieDemand] = []
        open_plots: list[PlotSortieDemand] = []
        open_v = open_d = 0
        tank_ticks = _ticks(policy.tank_capacity_l)
        endurance_ticks = _ticks(policy.endurance_min)

        def flush_sortie() -> None:
            nonlocal open_plots, open_v, open_d
            if not open_plots:
                return
            sorties.append(PlannedSortie(
                sortie_index=len(sorties) + 1,
                mission_query_id=open_plots[0].mission_query_id,
                ridge_sectors=tuple(sorted({p.ridge_sector for p in open_plots})),
                plot_codes=tuple(p.plot_code for p in open_plots),
                total_volume_l=round(open_v / 1_000_000.0, 6),
                total_duration_min=round(open_d / 1_000_000.0, 6),
                remaining_volume_l=round(policy.tank_capacity_l - open_v / 1_000_000.0, 6),
                remaining_duration_min=round(policy.endurance_min - open_d / 1_000_000.0, 6),
                volume_ticks=open_v,
                duration_ticks=open_d,
            ))
            open_plots = []
            open_v = open_d = 0

        def deadline_cannot_wait(demand: PlotSortieDemand, reason: str) -> bool:
            """True when deferring this plot to a later shift would land after its window closes."""
            if now_ts is None or demand.deadline_ts is None:
                return False
            if reason == DECLINE_DEADLINE_NO_NEXT_SHIFT:
                return True
            return demand.deadline_ts < now_ts + policy.next_shift_gap_s

        def window_already_closed(demand: PlotSortieDemand) -> bool:
            return (
                now_ts is not None
                and demand.deadline_ts is not None
                and demand.deadline_ts + policy.deadline_guard_s < now_ts
            )

        def decline(demand: PlotSortieDemand, reason: str, detail: str) -> None:
            at_risk_flag = deadline_cannot_wait(demand, reason)
            if at_risk_flag:
                at_risk.append(demand.plot_code)
            declined.append(DeclinedPlot(
                demand.mission_query_id, demand.plot_code, demand.ridge_sector,
                reason, detail, demand.deadline_ts, at_risk_flag,
                demand.final_priority_score, demand.volume_l, demand.duration_min,
            ))

        # Demands are re-derived in canonical rank order first, then ordered so that
        # plots whose control window closes before the next shift are adjudicated
        # ahead of background work. The ordering key is purely canonical, keeping
        # the plan invariant to batch boundaries and arrival order.
        demands: list[PlotSortieDemand] = []
        for zone in sorted(ranked, key=lambda z: z.rank):
            candidate = index.get(zone.canonical_key())
            if candidate is None:
                continue
            demands.append(self.derive_demand(zone, candidate, policy))

        def urgency_key(demand: PlotSortieDemand) -> tuple[int, int, float, str, str]:
            urgent = now_ts is not None and demand.deadline_ts is not None and (
                demand.deadline_ts < now_ts + policy.next_shift_gap_s
            )
            return (
                0 if urgent else 1,
                demand.deadline_ts if urgent and demand.deadline_ts is not None else 0,
                -demand.final_priority_score,
                demand.plot_code,
                demand.mission_query_id,
            )

        # Rank is the global deterministic priority; it is already canonical
        # (score, plot_code, mission_query_id) from sortie_rank.
        for demand in sorted(demands, key=urgency_key):
            if window_already_closed(demand):
                decline(
                    demand, DECLINE_DEADLINE_NO_NEXT_SHIFT,
                    f"deadline_ts={demand.deadline_ts} plus guard precedes now_ts={now_ts}; "
                    f"control window already closed for this plot",
                )
                continue

            # A plot whose window closes before the next shift can only be flown now.
            # It is admissible only if it fits a single sortie; otherwise dispatch
            # must know it is unrecoverable and adjudicate it before the window shuts.
            if deadline_cannot_wait(demand, DECLINE_DEADLINE_NO_NEXT_SHIFT) and not (
                demand.volume_ticks <= tank_ticks and demand.duration_ticks <= endurance_ticks
            ):
                decline(
                    demand, DECLINE_DEADLINE_NO_NEXT_SHIFT,
                    f"deadline_ts={demand.deadline_ts} closes before next shift; "
                    f"demand exceeds single-sortie tank/endurance",
                )
                continue

            if demand.volume_ticks > tank_ticks:
                decline(
                    demand, DECLINE_SINGLE_SORTIE,
                    f"volume_l={demand.volume_l:.6f}>tank_capacity_l={policy.tank_capacity_l:.6f}",
                )
                continue
            if demand.duration_ticks > endurance_ticks:
                decline(
                    demand, DECLINE_SINGLE_SORTIE,
                    f"duration_min={demand.duration_min:.6f}>endurance_min={policy.endurance_min:.6f}",
                )
                continue

            fits_tank = open_v + demand.volume_ticks <= tank_ticks
            fits_endurance = open_d + demand.duration_ticks <= endurance_ticks
            if open_plots and not (fits_tank and fits_endurance):
                flush_sortie()

            if not open_plots and len(sorties) >= policy.max_sorties_per_shift:
                decline(
                    demand, DECLINE_SORTIE_COUNT,
                    f"max_sorties_per_shift={policy.max_sorties_per_shift} exhausted",
                )
                continue

            if (demand.volume_ticks > deficit_volume + _EPS
                    or demand.duration_ticks > deficit_duration + _EPS):
                reason = (DECLINE_SHIFT_VOLUME
                          if demand.volume_ticks > deficit_volume + _EPS else DECLINE_SHIFT_DURATION)
                decline(
                    demand, reason,
                    f"remaining_shift_volume_l={max(0, deficit_volume) / 1e6:.6f}, "
                    f"remaining_shift_duration_min={max(0, deficit_duration) / 1e6:.6f}",
                )
                continue

            open_plots.append(demand)
            open_v += demand.volume_ticks
            open_d += demand.duration_ticks
            deficit_volume -= demand.volume_ticks
            deficit_duration -= demand.duration_ticks
            accepted.append(demand)

        flush_sortie()

        total_v = sum(s.volume_ticks for s in sorties)
        total_d = sum(s.duration_ticks for s in sorties)
        digest = self._schedule_digest(shift_id, sorties, accepted, declined, policy)
        return SortieSchedule(
            shift_id=shift_id,
            sorties=tuple(sorties),
            accepted=tuple(accepted),
            declined=tuple(declined),
            deadline_at_risk_plot_codes=tuple(sorted(at_risk)),
            total_volume_l=round(total_v / 1_000_000.0, 6),
            total_duration_min=round(total_d / 1_000_000.0, 6),
            tank_capacity_l=policy.tank_capacity_l,
            endurance_min=policy.endurance_min,
            volume_quota_l=policy.volume_quota_l,
            duration_quota_min=policy.duration_quota_min,
            max_sorties_per_shift=policy.max_sorties_per_shift,
            now_ts=now_ts,
            schedule_digest=digest,
        )

    def _schedule_digest(
        self,
        shift_id: str,
        sorties: Sequence[PlannedSortie],
        accepted: Sequence[PlotSortieDemand],
        declined: Sequence[DeclinedPlot],
        policy: SortieCapacityPolicy,
    ) -> str:
        payload = {
            "shift_id": shift_id,
            "capacity": {
                "tank_capacity_l": f"{policy.tank_capacity_l:.6f}",
                "endurance_min": f"{policy.endurance_min:.6f}",
                "volume_quota_l": f"{policy.volume_quota_l:.6f}",
                "duration_quota_min": f"{policy.duration_quota_min:.6f}",
                "max_sorties_per_shift": policy.max_sorties_per_shift,
            },
            "sorties": [
                {"i": s.sortie_index, "plots": list(s.plot_codes),
                 "v": f"{s.total_volume_l:.6f}", "d": f"{s.total_duration_min:.6f}"}
                for s in sorties
            ],
            "accepted": [[d.plot_code, d.mission_query_id] for d in accepted],
            "declined": sorted([d.plot_code, d.reason] for d in declined),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    # ------------------------------------------------------------------
    # Batch invariance: whole-orchard vs shuffled micro-batches
    # ------------------------------------------------------------------

    def plan_from_batches(
        self,
        batches: Sequence[Sequence[RankedSortieZone]],
        candidates: Sequence[PlotCandidate],
        policy: SortieCapacityPolicy,
        *,
        shift_id: str = "SHIFT-1",
        now_ts: int | None = None,
    ) -> SortieSchedule:
        """Schedule an out-of-order, arbitrarily chunked ranked stream as one global queue.

        Chunk boundaries and arrival order must not change the decision: every ranked
        zone from every batch is merged, re-keyed on the canonical global priority
        ``(-final_priority, plot_code, mission_query_id)``, and adjudicated exactly once.
        This mirrors a single whole-orchard pass regardless of how the stream was split.
        """
        merged: list[RankedSortieZone] = [z for batch in batches for z in batch]
        ordered = sorted(merged, key=lambda z: (-z.final_priority_score, z.plot_code, z.mission_query_id))
        canonical = tuple(
            RankedSortieZone(
                rank=i, mission_query_id=z.mission_query_id, plot_code=z.plot_code,
                ridge_sector=z.ridge_sector, raw_priority_score=z.raw_priority_score,
                safety_multiplier=z.safety_multiplier,
                final_priority_score=z.final_priority_score, acreage_weight=z.acreage_weight,
                wind_gust_ms=z.wind_gust_ms, veto_reason=z.veto_reason,
            )
            for i, z in enumerate(ordered, start=1)
        )
        return self.plan_schedule(canonical, candidates, policy, shift_id=shift_id, now_ts=now_ts)

    def verify_batch_invariance(
        self,
        candidates: Sequence[PlotCandidate],
        policy: SortieCapacityPolicy,
        store: FleetCheckpointStore,
        *,
        rounds: int = 3,
        batch_size: int = 5,
        shift_id: str = "SHIFT-1",
        now_ts: int | None = None,
    ) -> ScheduleParityReport:
        """Compare whole-orchard scheduling with shuffled micro-batch arrival over several rounds.

        The ranking pass itself is already five-path bit-exact; this validates the
        scheduling layer does not reintroduce batch-order sensitivity.
        """
        import random

        from orchard_uav_sort.sortie_rank import SortieRankService

        whole = SortieRankService().execute_mission_ranking(
            list(candidates), store, execution_mode="full_batch"
        )
        whole_plan = self.plan_schedule(
            whole.ranked_zones, candidates, policy, shift_id=shift_id, now_ts=now_ts
        )
        mismatches: list[str] = []
        batched_digest = ""
        for r in range(max(1, rounds)):
            shuffled = list(whole.ranked_zones)
            random.Random(1000 + r).shuffle(shuffled)
            batches = [shuffled[i:i + batch_size] for i in range(0, len(shuffled), batch_size)]
            batched = self.plan_from_batches(batches, candidates, policy, shift_id=shift_id, now_ts=now_ts)
            batched_digest = batched.schedule_digest
            if batched.schedule_digest != whole_plan.schedule_digest:
                mismatches.append(f"round={r + 1} digest_mismatch")
            if batched.accepted_plot_codes != whole_plan.accepted_plot_codes:
                mismatches.append(f"round={r + 1} accepted_set_mismatch")
        return ScheduleParityReport(
            rounds=max(1, rounds), items_per_round=len(candidates),
            all_passed=not mismatches, whole_digest=whole_plan.schedule_digest,
            batched_digest=batched_digest, mismatches=tuple(mismatches),
        )

    # ------------------------------------------------------------------
    # Atomic confirmation against the shared shift ledger
    # ------------------------------------------------------------------

    def bookings_from_plan(
        self, plan: SortieSchedule, *, team_id: str, shift_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Materialize idempotent booking payloads for every planned sortie."""
        shift = shift_id or plan.shift_id
        payloads: list[dict[str, Any]] = []
        for sortie in plan.sorties:
            codes = sortie.plot_codes
            key = f"{shift}:{team_id}:{sortie.mission_query_id}:{','.join(codes)}"
            payloads.append({
                "booking_key": key,
                "sortie_id": sortie.sortie_id,
                "shift_id": shift,
                "team_id": team_id,
                "mission_query_id": sortie.mission_query_id,
                "plot_codes": list(codes),
                "volume_l": sortie.total_volume_l,
                "duration_min": sortie.total_duration_min,
                "priority_score": max(
                    (d.final_priority_score for d in plan.accepted if d.plot_code in set(codes)),
                    default=0.0,
                ),
            })
        return payloads

    def confirm_shift_plan(
        self,
        plan: SortieSchedule,
        store: FleetCheckpointStore,
        *,
        team_id: str,
        weight_version: int,
        shift_id: str | None = None,
        allow_partial: bool = True,
    ) -> ShiftConfirmationResult:
        """Atomically reserve a team's sorties under the shared per-shift quota.

        Concurrent confirmations from independent teams are serialized by the store's
        ``BEGIN IMMEDIATE`` transaction; the sum of accepted volume/duration can never
        exceed the shift quota. Already-booked sorties replay idempotently.
        """
        shift = shift_id or plan.shift_id
        accepted, declined, ledger = store.confirm_sortie_bookings(
            shift_id=shift,
            team_id=team_id,
            bookings=self.bookings_from_plan(plan, team_id=team_id, shift_id=shift),
            quota_volume_l=plan.volume_quota_l,
            quota_duration_min=plan.duration_quota_min,
            weight_version=weight_version,
            allow_partial=allow_partial,
        )
        accepted_vol = round(sum(b.volume_l for b in accepted), 6)
        accepted_dur = round(sum(b.duration_min for b in accepted), 6)
        return ShiftConfirmationResult(
            shift_id=shift, team_id=team_id,
            accepted=tuple(accepted), declined=tuple(declined),
            accepted_volume_l=accepted_vol, accepted_duration_min=accepted_dur,
            consumed_volume_l=ledger.reserved_volume_l,
            consumed_duration_min=ledger.reserved_duration_min,
            volume_quota_l=ledger.quota_volume_l,
            duration_quota_min=ledger.quota_duration_min,
            remaining_volume_l=ledger.remaining_volume_l,
            remaining_duration_min=ledger.remaining_duration_min,
            accepted_sortie_count=len(accepted),
            allow_partial=allow_partial,
        )

    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------

    def run_schedule_benchmark(
        self, *, items: int = 600, batches: int = 30, seed: int = 202611
    ) -> ScheduleBenchReport:
        """Measure planning overhead versus the pure ranking baseline (must stay under 2x)."""
        import time
        import tracemalloc

        from orchard_uav_sort.plot_intake import IntakeWindow, build_synthetic_orchard_mission
        from orchard_uav_sort.sortie_rank import RankPolicy, SortieRankService

        n = max(10, int(items))
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("BENCH-SCHED", count=n, seed=seed, cutoff_ts=cutoff)
        batch_size = max(1, (n + max(1, batches) - 1) // max(1, batches))
        window = IntakeWindow(cutoff_ts=cutoff, micro_batch_size=batch_size)
        policy = SortieCapacityPolicy()
        rank_svc = SortieRankService()

        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            base_store = FleetCheckpointStore(":memory:")
            try:
                tracemalloc.reset_peak()
                t0 = time.perf_counter()
                base_res = rank_svc.execute_mission_ranking(
                    mission, base_store, window=window, execution_mode="micro_batch",
                    rank_policy=RankPolicy(top_k=n),
                )
                base_ms = max(1e-6, time.perf_counter() - t0) * 1000.0
                _, base_peak = tracemalloc.get_traced_memory()
            finally:
                base_store.close()

            sched_store = FleetCheckpointStore(":memory:")
            try:
                tracemalloc.reset_peak()
                t0 = time.perf_counter()
                sched_res = rank_svc.execute_mission_ranking(
                    mission, sched_store, window=window, execution_mode="micro_batch",
                    rank_policy=RankPolicy(top_k=n),
                )
                plan = self.plan_schedule(sched_res.ranked_zones, mission, policy, shift_id="BENCH-SHIFT")
                self.confirm_shift_plan(
                    plan, sched_store, team_id="BENCH-TEAM",
                    weight_version=sched_res.base_weight_version,
                )
                sched_ms = max(1e-6, time.perf_counter() - t0) * 1000.0
                _, sched_peak = tracemalloc.get_traced_memory()
            finally:
                sched_store.close()
        finally:
            if not tracing:
                tracemalloc.stop()

        parity = base_res.ranking_digest == sched_res.ranking_digest
        time_ratio = round(sched_ms / base_ms, 4)
        mem_ratio = round(sched_peak / max(1.0, float(base_peak)), 4)
        return ScheduleBenchReport(
            items=n, batches=batches,
            baseline_elapsed_ms=round(base_ms, 3), scheduled_elapsed_ms=round(sched_ms, 3),
            baseline_peak_kb=round(base_peak / 1024.0, 2), scheduled_peak_kb=round(sched_peak / 1024.0, 2),
            time_ratio=time_ratio, memory_ratio=mem_ratio,
            within_two_x=bool(time_ratio <= 2.0 and mem_ratio <= 2.0 and parity),
            parity_ok=parity,
        )

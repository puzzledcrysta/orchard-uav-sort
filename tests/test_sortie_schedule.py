"""Unit tests for sortie_schedule: tank/endurance packing, shift quota, deadlines, invariance."""

from __future__ import annotations

import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from orchard_uav_sort.fleet_ckpt import CapacityQuotaError, FleetCheckpointStore
from orchard_uav_sort.plot_intake import IntakeWindow, PlotCandidate, build_synthetic_orchard_mission
from orchard_uav_sort.sortie_rank import RankPolicy, SortieRankService
from orchard_uav_sort.sortie_schedule import (
    DECLINE_DEADLINE_NO_NEXT_SHIFT,
    DECLINE_SHIFT_VOLUME,
    DECLINE_SINGLE_SORTIE,
    SortieCapacityPolicy,
    SortieScheduleService,
)

CUTOFF = 1765200000


def _plot(
    code: str,
    *,
    mission: str = "M-SCHED",
    acres: float = 4.0,
    priority: float = 0.8,
    wind: float = 2.0,
    ferry: float = 300.0,
    deadline: int | None = None,
    ridge: str = "north_ridge",
    volume: float | None = None,
    duration: float | None = None,
) -> PlotCandidate:
    return PlotCandidate(
        mission_query_id=mission, plot_code=code, ridge_sector=ridge,
        slope_deg=15.0, canopy_density_idx=0.6, pest_pressure_idx=0.7,
        wind_gust_ms=wind, ferry_distance_m=ferry, humidity_pct=60.0,
        priority_score=priority, acreage_weight=acres, is_buffer_pad=False,
        dispatch_ts=CUTOFF - 60, deadline_ts=deadline,
        spray_volume_l=volume, flight_duration_min=duration,
    )


class TestSortieCapacityPolicy(unittest.TestCase):
    def test_default_quota_is_theoretical_full_shift_and_rejects_bad_values(self) -> None:
        pol = SortieCapacityPolicy(tank_capacity_l=20.0, max_sorties_per_shift=8, endurance_min=25.0)
        self.assertAlmostEqual(pol.volume_quota_l, 160.0)
        self.assertAlmostEqual(pol.duration_quota_min, 200.0)
        with self.assertRaises(ValueError):
            SortieCapacityPolicy(tank_capacity_l=0.0)
        with self.assertRaises(ValueError):
            SortieCapacityPolicy(max_sorties_per_shift=0)
        with self.assertRaises(ValueError):
            SortieCapacityPolicy(shift_volume_quota_l=-1.0)

    def test_explicit_quota_overrides_default(self) -> None:
        pol = SortieCapacityPolicy(shift_volume_quota_l=55.0, shift_duration_quota_min=70.0)
        self.assertEqual(pol.volume_quota_l, 55.0)
        self.assertEqual(pol.duration_quota_min, 70.0)
        self.assertIn("volume_quota_l", pol.to_dict())


class TestSortiePlanning(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SortieScheduleService()
        self.store = FleetCheckpointStore(":memory:")
        self.rank = SortieRankService()

    def tearDown(self) -> None:
        self.store.close()

    def _rank(self, mission: list[PlotCandidate]):
        return self.rank.execute_mission_ranking(
            mission, self.store, window=IntakeWindow(cutoff_ts=CUTOFF),
            rank_policy=RankPolicy(top_k=len(mission)),
        )

    def test_single_sortie_never_exceeds_tank_or_endurance(self) -> None:
        # 12 plots * 5 acres * 1.2 L/acre = 72 L total, tank is 20 L per sortie.
        mission = [_plot(f"P-{i:02d}", acres=5.0) for i in range(12)]
        res = self._rank(mission)
        plan = self.svc.plan_schedule(res.ranked_zones, mission, SortieCapacityPolicy())
        self.assertGreater(plan.sortie_count, 1)
        total = 0.0
        for sortie in plan.sorties:
            self.assertLessEqual(sortie.total_volume_l, 20.0 + 1e-9)
            self.assertLessEqual(sortie.total_duration_min, 25.0 + 1e-9)
            self.assertEqual(sortie.remaining_volume_l >= -1e-9, True)
            total += sortie.total_volume_l
        self.assertAlmostEqual(total, plan.total_volume_l, places=6)
        # Every plot is indivisible: each appears in exactly one sortie.
        seen = [c for s in plan.sorties for c in s.plot_codes]
        self.assertEqual(len(seen), len(set(seen)))

    def test_plot_larger_than_tank_is_declined_not_split(self) -> None:
        mission = [_plot("HUGE-01", volume=45.0, duration=5.0), _plot("OK-01", volume=5.0, duration=5.0)]
        res = self._rank(mission)
        plan = self.svc.plan_schedule(res.ranked_zones, mission, SortieCapacityPolicy())
        declined = {d.plot_code: d.reason for d in plan.declined}
        self.assertEqual(declined.get("HUGE-01"), DECLINE_SINGLE_SORTIE)
        self.assertIn("OK-01", plan.accepted_plot_codes)

    def test_shift_volume_quota_halts_acceptance_deterministically(self) -> None:
        mission = [_plot(f"P-{i:02d}", volume=10.0, duration=3.0) for i in range(6)]
        res = self._rank(mission)
        pol = SortieCapacityPolicy(tank_capacity_l=20.0, shift_volume_quota_l=25.0,
                                   max_sorties_per_shift=50)
        plan = self.svc.plan_schedule(res.ranked_zones, mission, pol)
        self.assertLessEqual(plan.total_volume_l, 25.0 + 1e-9)
        self.assertEqual(len(plan.accepted), 2)
        quota_declines = [d for d in plan.declined if d.reason == DECLINE_SHIFT_VOLUME]
        self.assertEqual(len(quota_declines), 4)

    def test_deadline_missed_plots_flagged_at_risk_and_not_scheduled(self) -> None:
        mission = [
            _plot("LATE-01", deadline=CUTOFF - 120, priority=0.99),
            _plot("ON-TIME-01", deadline=CUTOFF + 900, priority=0.5),
        ]
        res = self._rank(mission)
        plan = self.svc.plan_schedule(
            res.ranked_zones, mission, SortieCapacityPolicy(), now_ts=CUTOFF
        )
        self.assertIn("LATE-01", plan.deadline_at_risk_plot_codes)
        reasons = {d.plot_code: d.reason for d in plan.declined}
        self.assertEqual(reasons.get("LATE-01"), DECLINE_DEADLINE_NO_NEXT_SHIFT)
        self.assertIn("ON-TIME-01", plan.accepted_plot_codes)

    def test_plots_closing_before_next_shift_are_packed_first(self) -> None:
        mission = [
            _plot("BACKGROUND-01", priority=0.99, deadline=CUTOFF + 7200),
            _plot("URGENT-01", priority=0.10, deadline=CUTOFF + 300),
            _plot("BACKGROUND-02", priority=0.98, deadline=CUTOFF + 7200),
        ]
        res = self._rank(mission)
        plan = self.svc.plan_schedule(
            res.ranked_zones, mission, SortieCapacityPolicy(next_shift_gap_s=1800), now_ts=CUTOFF
        )
        self.assertEqual(plan.accepted_plot_codes[0], "URGENT-01")
        self.assertNotIn("URGENT-01", plan.deadline_at_risk_plot_codes)

    def test_reason_detail_and_at_risk_flag_are_serialized(self) -> None:
        mission = [_plot("LATE-02", deadline=CUTOFF - 5)]
        res = self._rank(mission)
        plan = self.svc.plan_schedule(res.ranked_zones, mission, SortieCapacityPolicy(), now_ts=CUTOFF)
        payload = plan.to_dict()
        decl = payload["declined"][0]
        self.assertEqual(decl["reason"], DECLINE_DEADLINE_NO_NEXT_SHIFT)
        self.assertTrue(decl["deadline_at_risk"])
        self.assertEqual(payload["deadline_at_risk_plot_codes"], ["LATE-02"])


class TestBatchInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SortieScheduleService()
        self.store = FleetCheckpointStore(":memory:")
        self.mission = build_synthetic_orchard_mission("M-INV", count=22, seed=314, cutoff_ts=CUTOFF)

    def tearDown(self) -> None:
        self.store.close()

    def test_whole_orchard_and_shuffled_batches_yield_identical_schedule(self) -> None:
        policy = SortieCapacityPolicy(max_sorties_per_shift=12)
        report = self.svc.verify_batch_invariance(
            self.mission, policy, self.store, rounds=4, batch_size=3
        )
        self.assertTrue(report.all_passed, msg=f"mismatches: {report.mismatches}")
        self.assertEqual(report.whole_digest, report.batched_digest)
        self.assertEqual(len(report.mismatches), 0)

    def test_batch_size_does_not_change_accepted_or_sorties(self) -> None:
        policy = SortieCapacityPolicy(max_sorties_per_shift=12)
        whole = SortieRankService().execute_mission_ranking(
            list(self.mission), self.store, window=IntakeWindow(cutoff_ts=CUTOFF), execution_mode="full_batch"
        )
        ref = self.svc.plan_schedule(whole.ranked_zones, self.mission, policy)
        for size in (1, 2, 7, 100):
            shuffled = list(whole.ranked_zones)
            import random

            random.Random(size).shuffle(shuffled)
            batches = [shuffled[i:i + size] for i in range(0, len(shuffled), size)]
            plan = self.svc.plan_from_batches(batches, self.mission, policy)
            self.assertEqual(plan.accepted_plot_codes, ref.accepted_plot_codes)
            self.assertEqual(plan.schedule_digest, ref.schedule_digest)


class TestConcurrentConfirmation(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SortieScheduleService()
        self.rank = SortieRankService()

    def _plan(self, store: FleetCheckpointStore, prefix: str, n: int, policy: SortieCapacityPolicy,
              volume: float = 9.0):
        mission = [_plot(f"{prefix}-{i:02d}", volume=volume, duration=4.0, mission=f"M-{prefix}")
                   for i in range(n)]
        res = self.rank.execute_mission_ranking(
            mission, store, window=IntakeWindow(cutoff_ts=CUTOFF), rank_policy=RankPolicy(top_k=n)
        )
        return self.svc.plan_schedule(res.ranked_zones, mission, policy, shift_id="SHIFT-X")

    def test_two_teams_cannot_jointly_exceed_shift_quota(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            # 6 sorties * 20 L = 120 L quota; each 19 L plot is its own sortie, so two
            # six-plot teams ask for 228 L total — the second team must be cut off.
            policy = SortieCapacityPolicy(max_sorties_per_shift=6)
            p1 = self._plan(store, "T1", 6, policy, volume=19.0)
            p2 = self._plan(store, "T2", 6, policy, volume=19.0)
            c1 = self.svc.confirm_shift_plan(p1, store, team_id="T-A", weight_version=1)
            c2 = self.svc.confirm_shift_plan(p2, store, team_id="T-B", weight_version=1)
            ledger = store.get_shift_ledger("SHIFT-X")
            self.assertIsNotNone(ledger)
            self.assertLessEqual(ledger.reserved_volume_l, ledger.quota_volume_l + 1e-6)
            self.assertLessEqual(ledger.reserved_duration_min, ledger.quota_duration_min + 1e-6)
            # The second team got fewer sorties than it asked for; the rest were declined.
            self.assertGreater(len(c2.declined), 0)
            self.assertLess(c2.accepted_sortie_count, 6)
            self.assertEqual(
                c1.accepted_volume_l + c2.accepted_volume_l,
                ledger.reserved_volume_l,
            )
            self.assertTrue(
                all(d["reason"].startswith("shift_") for d in c2.declined)
            )
        finally:
            store.close()

    def test_idempotent_confirmation_does_not_double_book_capacity(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            policy = SortieCapacityPolicy(max_sorties_per_shift=4)
            plan = self._plan(store, "T1", 4, policy)
            first = self.svc.confirm_shift_plan(plan, store, team_id="T-A", weight_version=1)
            ledger1 = store.get_shift_ledger("SHIFT-X")
            second = self.svc.confirm_shift_plan(plan, store, team_id="T-A", weight_version=1)
            ledger2 = store.get_shift_ledger("SHIFT-X")
            self.assertEqual(first.accepted_sortie_count, second.accepted_sortie_count)
            self.assertEqual(ledger1.reserved_volume_l, ledger2.reserved_volume_l)
            self.assertEqual(ledger1.confirmed_sortie_count, ledger2.confirmed_sortie_count)
        finally:
            store.close()

    def test_all_or_nothing_confirmation_rolls_back_on_overflow(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            # Quota is 3 * 20 L = 60 L. The first team fills 3 x 19 L = 57 L, leaving
            # only 3 L, so the second team's plan cannot fit at all and must roll back.
            policy = SortieCapacityPolicy(max_sorties_per_shift=3)
            p1 = self._plan(store, "T1", 3, policy, volume=19.0)
            self.svc.confirm_shift_plan(p1, store, team_id="T-A", weight_version=1)
            before = store.get_shift_ledger("SHIFT-X")

            p2 = self._plan(store, "T2", 3, policy, volume=19.0)
            with self.assertRaises(CapacityQuotaError):
                self.svc.confirm_shift_plan(
                    p2, store, team_id="T-B", weight_version=1, allow_partial=False
                )
            after = store.get_shift_ledger("SHIFT-X")
            self.assertEqual(before.reserved_volume_l, after.reserved_volume_l)
            self.assertEqual(len(store.list_sortie_bookings(shift_id="SHIFT-X")), 3)
        finally:
            store.close()

    def test_booking_survives_weight_rollback_and_reconciliation_still_sees_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FleetCheckpointStore(Path(tmpdir) / "sched.sqlite3")
            try:
                policy = SortieCapacityPolicy(max_sorties_per_shift=4)
                plan = self._plan(store, "T1", 3, policy)
                conf = self.svc.confirm_shift_plan(plan, store, team_id="T-A", weight_version=1)
                self.assertGreater(conf.accepted_sortie_count, 0)

                # Commit a new weight version, then roll it back: active bookings must remain.
                from orchard_uav_sort.fleet_ckpt import DEFAULT_FEATURE_WEIGHTS

                store.commit_version_update(
                    idempotency_key="sched-v2", mission_query_id="M-T1", expected_version=1,
                    new_weights=dict(DEFAULT_FEATURE_WEIGHTS), new_bias=0.5, new_step_index=1,
                    learning_rate=0.05, active_plot_count=3,
                    pre_commit_digest="d", post_commit_digest="d",
                    feature_means={}, feature_stds={},
                )
                store.rollback_to_version(1, reason="test_rollback", expected_active_version=2)

                active = store.list_sortie_bookings(shift_id="SHIFT-X", status="ACTIVE")
                self.assertEqual(len(active), conf.accepted_sortie_count)
                ledger = store.get_shift_ledger("SHIFT-X")
                self.assertEqual(ledger.reserved_volume_l, conf.accepted_volume_l)
            finally:
                store.close()

    def test_cancel_booking_returns_capacity(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            policy = SortieCapacityPolicy(max_sorties_per_shift=4)
            plan = self._plan(store, "T1", 3, policy)
            conf = self.svc.confirm_shift_plan(plan, store, team_id="T-A", weight_version=1)
            first = store.list_sortie_bookings(shift_id="SHIFT-X", status="ACTIVE")[0]
            before = store.get_shift_ledger("SHIFT-X").reserved_volume_l
            after = store.cancel_sortie_booking(first.booking_key)
            self.assertIsNotNone(after)
            self.assertLess(after.reserved_volume_l, before)
            self.assertEqual(
                len(store.list_sortie_bookings(shift_id="SHIFT-X", status="ACTIVE")),
                conf.accepted_sortie_count - 1,
            )
        finally:
            store.close()


    def test_concurrent_connections_on_wal_file_never_overbook(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(Path(tmpdir) / "shift_concurrent.sqlite3")
            coordinator = FleetCheckpointStore(db)
            try:
                policy = SortieCapacityPolicy(max_sorties_per_shift=5)
                p1 = self._plan(coordinator, "T1", 5, policy, volume=19.0)
                p2 = self._plan(coordinator, "T2", 5, policy, volume=19.0)
            finally:
                coordinator.close()

            store_a = FleetCheckpointStore(db)
            store_b = FleetCheckpointStore(db)
            outcomes: dict[str, object] = {}
            barrier = threading.Barrier(2)

            def run(team: str, plan, store: FleetCheckpointStore) -> None:
                barrier.wait()
                try:
                    outcomes[team] = self.svc.confirm_shift_plan(
                        plan, store, team_id=team, weight_version=1
                    )
                finally:
                    store.close()

            ta = threading.Thread(target=run, args=("T-A", p1, store_a))
            tb = threading.Thread(target=run, args=("T-B", p2, store_b))
            ta.start()
            tb.start()
            ta.join(timeout=10)
            tb.join(timeout=10)

            check = FleetCheckpointStore(db)
            try:
                ledger = check.get_shift_ledger("SHIFT-X")
                self.assertIsNotNone(ledger)
                self.assertLessEqual(ledger.reserved_volume_l, ledger.quota_volume_l + 1e-6)
                self.assertLessEqual(ledger.reserved_duration_min, ledger.quota_duration_min + 1e-6)
                self.assertEqual(
                    ledger.reserved_volume_l,
                    round(sum(outcomes[t].accepted_volume_l for t in outcomes), 6),
                )
                active = check.list_sortie_bookings(shift_id="SHIFT-X", status="ACTIVE")
                self.assertEqual(len(active), ledger.confirmed_sortie_count)
            finally:
                check.close()


class TestScheduleBenchmark(unittest.TestCase):
    def test_scheduling_overhead_stays_within_two_x_baseline(self) -> None:
        report = SortieScheduleService().run_schedule_benchmark(items=240, batches=12)
        self.assertTrue(report.parity_ok)
        self.assertTrue(report.within_two_x,
                        msg=f"time_ratio={report.time_ratio} mem_ratio={report.memory_ratio}")
        self.assertLessEqual(report.time_ratio, 2.0)
        self.assertLessEqual(report.memory_ratio, 2.0)


if __name__ == "__main__":
    unittest.main()

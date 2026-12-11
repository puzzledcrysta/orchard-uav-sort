"""Unit tests for zone_audit: pre/post-commit digest parity, cross-ridge telemetry, and mission holds."""

from __future__ import annotations

import unittest
from dataclasses import replace

from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore
from orchard_uav_sort.plot_intake import IntakeWindow, PlotCandidate, build_synthetic_orchard_mission
from orchard_uav_sort.sortie_rank import RankPolicy, SortieRankService
from orchard_uav_sort.zone_audit import AuditThresholds, ZoneAuditService


class TestZoneAuditService(unittest.TestCase):
    def setUp(self) -> None:
        self.store = FleetCheckpointStore(":memory:")
        self.rank = SortieRankService()
        self.audit = ZoneAuditService()

    def tearDown(self) -> None:
        self.store.close()

    def test_approved_mission_commits_and_verifies_exact_post_commit_digest(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("M-AUD-OK", count=14, seed=11, cutoff_ts=cutoff)
        res = self.rank.execute_mission_ranking(
            mission, self.store, window=IntakeWindow(cutoff_ts=cutoff), rank_policy=RankPolicy(top_k=5)
        )
        verdict = self.audit.audit_and_commit_mission(
            res,
            self.store,
            idempotency_key="aud-ok-1",
            thresholds=AuditThresholds(
                max_cross_ridge_score_spread=5.0,
                max_cross_ridge_residual_spread=5.0,
                max_veto_ratio=0.70,
            ),
        )
        self.assertEqual(verdict.mission_status, "APPROVED")
        self.assertTrue(verdict.digests_match)
        self.assertEqual(verdict.pre_commit_digest, verdict.post_commit_digest)
        self.assertEqual(verdict.committed_version, 2)
        self.assertEqual(self.store.get_active_version().version, 2)

    def test_excessive_cross_ridge_drift_holds_mission_without_advancing_weights(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("M-AUD-DRIFT", count=14, seed=22, cutoff_ts=cutoff)
        res = self.rank.execute_mission_ranking(
            mission, self.store, window=IntakeWindow(cutoff_ts=cutoff)
        )
        tight = AuditThresholds(
            max_cross_ridge_score_spread=0.001,
            max_cross_ridge_residual_spread=0.001,
        )
        verdict = self.audit.audit_and_commit_mission(
            res,
            self.store,
            idempotency_key="aud-hold-1",
            thresholds=tight,
            allow_commit_on_hold=False,
        )
        self.assertEqual(verdict.mission_status, "HOLD")
        self.assertIsNone(verdict.committed_version)
        self.assertGreater(len(verdict.hold_reasons), 0)
        self.assertEqual(self.store.get_active_version().version, 1)

    def test_post_commit_parity_detects_tampered_persisted_weights(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("M-AUD-TAMP", count=10, seed=33, cutoff_ts=cutoff)
        res = self.rank.execute_mission_ranking(
            mission, self.store, window=IntakeWindow(cutoff_ts=cutoff)
        )
        pre_digest = self.audit.compute_priority_reconciliation_digest(res)
        active = self.store.get_active_version()
        tampered = replace(active, bias=res.updated_bias + 0.12345, weights=res.updated_weights, step_index=res.next_step_index)
        post_digest, ok = self.audit.verify_post_commit_parity(res, tampered, pre_digest)
        self.assertFalse(ok)
        self.assertNotEqual(pre_digest, post_digest)

    def test_high_wind_veto_ratio_triggers_safety_hold(self) -> None:
        cutoff = 1765200000
        windy_plots = [
            PlotCandidate(
                mission_query_id="M-GALE",
                plot_code=f"G-{i:02d}",
                ridge_sector="north_ridge",
                slope_deg=15.0,
                canopy_density_idx=0.6,
                pest_pressure_idx=0.7,
                wind_gust_ms=10.5 if i < 4 else 2.5,
                ferry_distance_m=300.0 + i * 20.0,
                humidity_pct=60.0,
                priority_score=0.7,
                acreage_weight=4.0,
                is_buffer_pad=False,
                dispatch_ts=cutoff - 60,
            )
            for i in range(5)
        ]
        res = self.rank.execute_mission_ranking(
            windy_plots, self.store, window=IntakeWindow(cutoff_ts=cutoff)
        )
        verdict = self.audit.audit_and_commit_mission(
            res,
            self.store,
            idempotency_key="aud-gale-1",
            thresholds=AuditThresholds(max_veto_ratio=0.50),
        )
        self.assertEqual(verdict.mission_status, "HOLD")
        self.assertTrue(any("excessive_wind_veto_ratio" in r for r in verdict.hold_reasons))

    def test_replayed_idempotent_audit_commit_reports_replayed_status(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("M-AUD-REP", count=12, seed=44, cutoff_ts=cutoff)
        res = self.rank.execute_mission_ranking(
            mission, self.store, window=IntakeWindow(cutoff_ts=cutoff)
        )
        loose = AuditThresholds(
            max_cross_ridge_score_spread=5.0,
            max_cross_ridge_residual_spread=5.0,
            max_veto_ratio=0.80,
        )
        first = self.audit.audit_and_commit_mission(
            res, self.store, idempotency_key="aud-rep-key", thresholds=loose
        )
        second = self.audit.audit_and_commit_mission(
            res, self.store, idempotency_key="aud-rep-key", thresholds=loose
        )
        self.assertEqual(first.mission_status, "APPROVED")
        self.assertEqual(second.mission_status, "REPLAYED")
        self.assertTrue(second.replayed_commit)
        self.assertEqual(first.committed_version, second.committed_version)

    def test_reconciliation_digest_identical_between_micro_and_ridge_sharded(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("M-AUD-PAR", count=16, seed=88, cutoff_ts=cutoff)
        win = IntakeWindow(cutoff_ts=cutoff, micro_batch_size=3)
        r_micro = self.rank.execute_mission_ranking(
            mission, self.store, window=win, execution_mode="micro_batch"
        )
        r_ridge = self.rank.execute_mission_ranking(
            mission, self.store, window=win, execution_mode="ridge_sharded"
        )
        d_micro = self.audit.compute_priority_reconciliation_digest(r_micro)
        d_ridge = self.audit.compute_priority_reconciliation_digest(r_ridge)
        self.assertEqual(d_micro, d_ridge)


if __name__ == "__main__":
    unittest.main()

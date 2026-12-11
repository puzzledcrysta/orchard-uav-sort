"""Unit tests for sortie_rank: gradient clipping, decay step update, and deterministic top-K sorting."""

from __future__ import annotations

import unittest

from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore
from orchard_uav_sort.plot_intake import (
    FEATURE_NAMES,
    IntakeWindow,
    PlotCandidate,
    build_synthetic_orchard_mission,
)
from orchard_uav_sort.sortie_rank import EXECUTION_MODES, RankPolicy, SortieRankService


def _tied_plot(plot_code: str, mission_id: str = "M-TIE") -> PlotCandidate:
    return PlotCandidate(
        mission_query_id=mission_id,
        plot_code=plot_code,
        ridge_sector="north_ridge",
        slope_deg=15.0,
        canopy_density_idx=0.65,
        pest_pressure_idx=0.70,
        wind_gust_ms=2.5,
        ferry_distance_m=400.0,
        humidity_pct=60.0,
        priority_score=0.80,
        acreage_weight=5.0,
        is_buffer_pad=False,
        dispatch_ts=1765199000,
    )


class TestSortieRankService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SortieRankService()
        self.store = FleetCheckpointStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_all_five_execution_modes_produce_identical_ranking_digest(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission(
            "M-RANK-5M", count=18, seed=2026, cutoff_ts=cutoff
        )
        win = IntakeWindow(cutoff_ts=cutoff, micro_batch_size=3)
        rpol = RankPolicy(top_k=5, max_grad_norm=0.5)

        results = [
            self.svc.execute_mission_ranking(
                mission, self.store, window=win, rank_policy=rpol, execution_mode=mode
            )
            for mode in EXECUTION_MODES
        ]
        ref = results[0]
        for res in results[1:]:
            self.assertEqual(res.ranking_digest, ref.ranking_digest)
            self.assertEqual(res.updated_weights, ref.updated_weights)
            self.assertEqual(res.updated_bias, ref.updated_bias)
            self.assertEqual(res.top_k_zones, ref.top_k_zones)

    def test_global_gradient_norm_clipping_caps_large_gradients(self) -> None:
        huge_grads = {f: 3.0 for f in FEATURE_NAMES}
        clip = self.svc.clip_gradient_vector(huge_grads, 4.0, max_grad_norm=1.25)
        self.assertTrue(clip.was_clipped)
        self.assertGreater(clip.raw_l2_norm, 1.25)
        self.assertAlmostEqual(clip.clipped_l2_norm, 1.25, places=8)

        small_grads = {f: 0.05 for f in FEATURE_NAMES}
        unclipped = self.svc.clip_gradient_vector(small_grads, 0.05, max_grad_norm=2.0)
        self.assertFalse(unclipped.was_clipped)
        self.assertEqual(unclipped.clip_scale, 1.0)

    def test_learning_rate_decay_monotonic_and_respects_floor(self) -> None:
        pol = RankPolicy(lr_decay_rate=0.25, min_learning_rate=0.01)
        lr0 = self.svc.compute_decayed_learning_rate(0.10, 0, pol)
        lr4 = self.svc.compute_decayed_learning_rate(0.10, 4, pol)
        lr500 = self.svc.compute_decayed_learning_rate(0.10, 500, pol)
        self.assertEqual(lr0, 0.1)
        self.assertAlmostEqual(lr4, 0.05, places=10)
        self.assertEqual(lr500, 0.01)

    def test_deterministic_tie_breaking_by_plot_code_and_mission_id(self) -> None:
        tied = [
            _tied_plot("NR-003", "M-B"),
            _tied_plot("NR-001", "M-B"),
            _tied_plot("NR-002", "M-A"),
            _tied_plot("NR-001", "M-A"),
        ]
        res = self.svc.execute_mission_ranking(
            tied,
            self.store,
            window=IntakeWindow(cutoff_ts=1765200000, micro_batch_size=2),
            rank_policy=RankPolicy(top_k=4),
            execution_mode="shuffled",
            shuffle_seed=99,
        )
        ordered_pairs = [(z.plot_code, z.mission_query_id) for z in res.ranked_zones]
        self.assertEqual(
            ordered_pairs,
            [
                ("NR-001", "M-A"),
                ("NR-001", "M-B"),
                ("NR-002", "M-A"),
                ("NR-003", "M-B"),
            ],
        )

    def test_future_dispatch_window_plots_never_affect_weights_or_top_k(self) -> None:
        cutoff = 1765200000
        base = build_synthetic_orchard_mission(
            "M-CUT", count=10, seed=55, include_pads=False, include_future=False, cutoff_ts=cutoff
        )
        with_future = base + [
            PlotCandidate(
                mission_query_id="M-CUT",
                plot_code="FUTURE-EXTREME",
                ridge_sector="north_ridge",
                slope_deg=1.0,
                canopy_density_idx=0.99,
                pest_pressure_idx=9.99,
                wind_gust_ms=0.5,
                ferry_distance_m=10.0,
                humidity_pct=70.0,
                priority_score=50.0,
                acreage_weight=50.0,
                is_buffer_pad=False,
                dispatch_ts=cutoff + 10,
            )
        ]
        win = IntakeWindow(cutoff_ts=cutoff, micro_batch_size=3)
        r_base = self.svc.execute_mission_ranking(base, self.store, window=win)
        r_fut = self.svc.execute_mission_ranking(with_future, self.store, window=win)
        self.assertEqual(r_base.ranking_digest, r_fut.ranking_digest)
        self.assertEqual(r_base.updated_weights, r_fut.updated_weights)
        self.assertNotIn("FUTURE-EXTREME", [z.plot_code for z in r_fut.ranked_zones])

    def test_vetoed_high_wind_plots_excluded_from_top_k_zones(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission(
            "M-VETO-RANK", count=14, seed=202611, cutoff_ts=cutoff
        )
        res = self.svc.execute_mission_ranking(
            mission, self.store, window=IntakeWindow(cutoff_ts=cutoff), rank_policy=RankPolicy(top_k=14)
        )
        self.assertGreater(len(res.vetoed_plot_codes), 0)
        ranked_codes = {z.plot_code for z in res.ranked_zones}
        for veto_code in res.vetoed_plot_codes:
            self.assertNotIn(veto_code, ranked_codes)


if __name__ == "__main__":
    unittest.main()

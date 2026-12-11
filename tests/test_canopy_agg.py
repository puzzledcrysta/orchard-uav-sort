"""Unit tests for canopy_agg: exact-precision multi-ridge reduction and 5-mode bit parity."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from orchard_uav_sort.canopy_agg import CanopyAggService
from orchard_uav_sort.drift_veto import DriftVetoService
from orchard_uav_sort.fleet_ckpt import DEFAULT_FEATURE_WEIGHTS
from orchard_uav_sort.plot_intake import FEATURE_NAMES, PlotCandidate, build_synthetic_orchard_mission
from orchard_uav_sort.slope_norm import SlopeNormService


class TestCanopyAggService(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = SlopeNormService()
        self.drift = DriftVetoService()
        self.agg = CanopyAggService(self.norm)
        self.mission = build_synthetic_orchard_mission(
            "M-AGG-01", count=18, seed=77, include_pads=True, include_future=False
        )

    def _run_sharded_reduction(self, shards: list[list[PlotCandidate]]):
        all_items = [p for s in shards for p in s]
        drift_rep = self.drift.arbitrate_batch(all_items)
        mults = {k: v.safety_weight_multiplier for k, v in drift_rep.verdicts.items()}
        moments = [
            self.agg.compute_shard_feature_moments(s, weight_multipliers=mults)
            for s in shards
        ]
        stats = self.agg.merge_feature_moments(moments)
        accs = []
        for idx, s in enumerate(shards):
            normed = [
                self.norm.normalize_plot(c, stats, weight_multiplier=mults.get(c.canonical_key(), 1.0))
                for c in s
            ]
            accs.append(
                self.agg.accumulate_shard(
                    normed,
                    DEFAULT_FEATURE_WEIGHTS,
                    0.5,
                    shard_label=f"s{idx}",
                    drift_report=drift_rep,
                )
            )
        merged = self.agg.merge_accumulators(accs)
        return stats, self.agg.finalize_reduction(merged)

    def test_five_partition_modes_yield_bit_exact_reduction(self) -> None:
        full_stats, full_res = self._run_sharded_reduction([self.mission])
        single_stats, single_res = self._run_sharded_reduction([[p] for p in self.mission])
        micro_stats, micro_res = self._run_sharded_reduction(
            [self.mission[i : i + 3] for i in range(0, len(self.mission), 3)]
        )
        shuffled = list(self.mission)
        random.Random(909).shuffle(shuffled)
        shuf_stats, shuf_res = self._run_sharded_reduction(
            [shuffled[i : i + 4] for i in range(0, len(shuffled), 4)]
        )
        by_ridge: dict[str, list[PlotCandidate]] = {}
        for p in self.mission:
            by_ridge.setdefault(p.ridge_sector, []).append(p)
        ridge_stats, ridge_res = self._run_sharded_reduction(
            [by_ridge[k] for k in sorted(by_ridge.keys())]
        )

        for other_stats, other_res in (
            (single_stats, single_res),
            (micro_stats, micro_res),
            (shuf_stats, shuf_res),
            (ridge_stats, ridge_res),
        ):
            self.assertEqual(other_stats, full_stats)
            self.assertEqual(other_res.reduction_digest, full_res.reduction_digest)
            self.assertEqual(other_res.grad_weights, full_res.grad_weights)
            self.assertEqual(other_res.grad_bias, full_res.grad_bias)
            self.assertEqual(other_res.mean_weighted_loss, full_res.mean_weighted_loss)

    def test_buffer_pad_plots_contribute_exact_zero_to_gradients(self) -> None:
        no_pads = [p for p in self.mission if not p.is_buffer_pad]
        _, res_clean = self._run_sharded_reduction([no_pads])
        _, res_with_pads = self._run_sharded_reduction([self.mission])

        self.assertEqual(res_with_pads.grad_weights, res_clean.grad_weights)
        self.assertEqual(res_with_pads.grad_bias, res_clean.grad_bias)
        self.assertEqual(res_with_pads.total_effective_weight, res_clean.total_effective_weight)
        self.assertEqual(res_with_pads.reduction_digest, res_clean.reduction_digest)
        self.assertEqual(res_with_pads.pad_skipped_count, 2)

    def test_parallel_feature_moment_merge_handles_large_offset(self) -> None:
        integer_ferry = [
            replace(p, ferry_distance_m=float(int(p.ferry_distance_m)))
            for p in self.mission
        ]
        shifted = [
            replace(p, ferry_distance_m=p.ferry_distance_m + 1_000_000_000.0)
            for p in integer_ferry
        ]
        st_full, res_full = self._run_sharded_reduction([integer_ferry])
        st_shift_full, res_shift_full = self._run_sharded_reduction([shifted])
        st_shift_shard, res_shift_shard = self._run_sharded_reduction(
            [shifted[i : i + 5] for i in range(0, len(shifted), 5)]
        )
        self.assertEqual(
            st_shift_shard["ferry_distance_m"].std, st_full["ferry_distance_m"].std
        )
        self.assertEqual(res_shift_shard.reduction_digest, res_full.reduction_digest)
        self.assertEqual(res_shift_shard.reduction_digest, res_shift_full.reduction_digest)
        self.assertAlmostEqual(
            st_shift_full["ferry_distance_m"].mean - st_full["ferry_distance_m"].mean,
            1_000_000_000.0,
            places=6,
        )

    def test_merge_accumulators_is_commutative_over_shard_order(self) -> None:
        stats = self.norm.compute_feature_stats(self.mission)
        normed = [self.norm.normalize_plot(c, stats) for c in self.mission]
        a1 = self.agg.accumulate_shard(normed[:5], DEFAULT_FEATURE_WEIGHTS, 0.5, shard_label="a")
        a2 = self.agg.accumulate_shard(normed[5:12], DEFAULT_FEATURE_WEIGHTS, 0.5, shard_label="b")
        a3 = self.agg.accumulate_shard(normed[12:], DEFAULT_FEATURE_WEIGHTS, 0.5, shard_label="c")

        r_fwd = self.agg.finalize_reduction(self.agg.merge_accumulators([a1, a2, a3]))
        r_rev = self.agg.finalize_reduction(self.agg.merge_accumulators([a3, a1, a2]))
        self.assertEqual(r_fwd.reduction_digest, r_rev.reduction_digest)
        self.assertEqual(r_fwd.ridge_summaries, r_rev.ridge_summaries)

    def test_empty_or_all_padded_shard_finalizes_to_zero_safely(self) -> None:
        pads_only = [p for p in self.mission if p.is_buffer_pad]
        _, res = self._run_sharded_reduction([pads_only])
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.total_effective_weight, 0.0)
        self.assertEqual(res.grad_bias, 0.0)
        self.assertTrue(all(res.grad_weights[f] == 0.0 for f in FEATURE_NAMES))

    def test_ridge_summaries_cover_all_active_sectors(self) -> None:
        _, res = self._run_sharded_reduction([self.mission])
        sectors = [r.ridge_sector for r in res.ridge_summaries]
        self.assertEqual(sectors, sorted(sectors))
        self.assertGreaterEqual(len(sectors), 3)
        self.assertEqual(sum(r.active_count for r in res.ridge_summaries), res.active_count)


if __name__ == "__main__":
    unittest.main()

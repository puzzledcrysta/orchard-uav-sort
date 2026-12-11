"""Unit tests for slope_norm: shift invariance, zero-variance guard, sentinel isolation, and weight loading."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore
from orchard_uav_sort.plot_intake import FEATURE_NAMES, PlotCandidate, build_synthetic_orchard_mission
from orchard_uav_sort.slope_norm import NormalizationConfig, SlopeNormService


def _parcel(
    code: str,
    *,
    slope: float = 12.0,
    canopy: float = 0.6,
    pest: float = 0.5,
    wind: float = 3.0,
    ferry: float = 300.0,
    humidity: float = 60.0,
    weight: float = 4.0,
    is_pad: bool = False,
) -> PlotCandidate:
    return PlotCandidate(
        mission_query_id="M-NORM-01",
        plot_code=code,
        ridge_sector="north_ridge",
        slope_deg=slope,
        canopy_density_idx=canopy,
        pest_pressure_idx=pest,
        wind_gust_ms=wind,
        ferry_distance_m=ferry,
        humidity_pct=humidity,
        priority_score=0.65,
        acreage_weight=weight,
        is_buffer_pad=is_pad,
        dispatch_ts=1765199000,
    )


class TestSlopeNormService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SlopeNormService()
        self.store = FleetCheckpointStore(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_large_offset_ferry_distance_shift_invariance(self) -> None:
        base_plots = [
            _parcel("P-01", ferry=220.0, slope=10.0),
            _parcel("P-02", ferry=480.0, slope=20.0),
            _parcel("P-03", ferry=910.0, slope=30.0),
            _parcel("P-04", ferry=1350.0, slope=15.0),
        ]
        shifted_plots = [
            replace(p, ferry_distance_m=p.ferry_distance_m + 1_000_000_000.0)
            for p in base_plots
        ]
        b_base = self.svc.normalize_mission(base_plots, self.store)
        b_shift = self.svc.normalize_mission(shifted_plots, self.store)

        self.assertAlmostEqual(
            b_base.stats["ferry_distance_m"].std,
            b_shift.stats["ferry_distance_m"].std,
            places=10,
        )
        for p_b, p_s in zip(b_base.normalized_plots, b_shift.normalized_plots):
            self.assertEqual(
                p_b.z_features["ferry_distance_m"],
                p_s.z_features["ferry_distance_m"],
            )

    def test_zero_variance_feature_guarded_without_nan_or_inf(self) -> None:
        plots = [
            _parcel("P-01", slope=18.5, canopy=0.7, pest=0.2),
            _parcel("P-02", slope=18.5, canopy=0.7, pest=0.8),
            _parcel("P-03", slope=18.5, canopy=0.7, pest=0.5),
        ]
        bundle = self.svc.normalize_mission(plots, self.store)
        self.assertTrue(bundle.stats["slope_deg"].is_zero_variance)
        self.assertEqual(bundle.stats["slope_deg"].std, 0.0)
        for np_rec in bundle.normalized_plots:
            self.assertEqual(np_rec.z_features["slope_deg"], 0.0)
            self.assertEqual(np_rec.z_features["canopy_density_idx"], 0.0)
            for val in np_rec.z_features.values():
                self.assertTrue(math.isfinite(val))

    def test_anemometer_dropout_sentinel_isolated_from_wind_stats(self) -> None:
        clean_plots = [
            _parcel("P-01", wind=2.0),
            _parcel("P-02", wind=4.0),
            _parcel("P-03", wind=6.0),
        ]
        with_dropout = clean_plots + [_parcel("P-04", wind=-999.0)]
        clean_stats = self.svc.compute_feature_stats(clean_plots)
        drop_stats = self.svc.compute_feature_stats(with_dropout)

        self.assertEqual(drop_stats["wind_gust_ms"].mean, clean_stats["wind_gust_ms"].mean)
        self.assertEqual(drop_stats["wind_gust_ms"].std, clean_stats["wind_gust_ms"].std)
        self.assertEqual(drop_stats["wind_gust_ms"].dropout_count, 1)

        norm_drop = self.svc.normalize_plot(with_dropout[-1], drop_stats)
        self.assertEqual(norm_drop.z_features["wind_gust_ms"], 0.0)
        self.assertIn("wind_gust_ms", norm_drop.sanitized_fields)

    def test_buffer_pad_plots_contribute_exact_zero_to_stats(self) -> None:
        valid = [
            _parcel("P-01", slope=10.0, pest=0.3, weight=2.0),
            _parcel("P-02", slope=26.0, pest=0.9, weight=6.0),
        ]
        padded = valid + [
            _parcel("PAD-01", slope=88.0, pest=99.0, weight=50.0, is_pad=True)
        ]
        st_valid = self.svc.compute_feature_stats(valid)
        st_padded = self.svc.compute_feature_stats(padded)
        for fname in FEATURE_NAMES:
            self.assertEqual(st_valid[fname], st_padded[fname])

        norm_pad = self.svc.normalize_plot(padded[-1], st_padded)
        self.assertFalse(norm_pad.is_active)
        self.assertEqual(norm_pad.effective_weight, 0.0)
        self.assertTrue(all(v == 0.0 for v in norm_pad.z_features.values()))

    def test_reads_pinned_active_weights_from_fleet_ckpt(self) -> None:
        active = self.store.get_active_version()
        custom_w = dict(active.weights)
        custom_w["pest_pressure_idx"] = 0.88
        self.store.commit_version_update(
            idempotency_key="norm-test-v2",
            mission_query_id="M-NORM-01",
            expected_version=active.version,
            new_weights=custom_w,
            new_bias=0.77,
            new_step_index=1,
            learning_rate=0.04,
            active_plot_count=2,
            pre_commit_digest="d1",
            post_commit_digest="d1",
            feature_means={f: 0.0 for f in FEATURE_NAMES},
            feature_stds={f: 1.0 for f in FEATURE_NAMES},
        )
        plots = [_parcel("P-01", pest=0.2), _parcel("P-02", pest=0.8)]
        bundle = self.svc.normalize_mission(plots, self.store)
        self.assertEqual(bundle.active_weight_version, 2)
        self.assertEqual(bundle.active_weights["pest_pressure_idx"], 0.88)
        self.assertEqual(bundle.active_bias, 0.77)

    def test_z_score_clipping_bounds_extreme_outliers(self) -> None:
        cfg = NormalizationConfig(clip_z_abs=2.5)
        plots = build_synthetic_orchard_mission("M-CLIP", count=14, seed=9, include_pads=False, include_future=False)
        plots.append(_parcel("OUTLIER-01", slope=85.0, pest=50.0, ferry=50000.0))
        bundle = self.svc.normalize_mission(plots, self.store, config=cfg)
        for np_rec in bundle.normalized_plots:
            for val in np_rec.z_features.values():
                self.assertLessEqual(abs(val), 2.5)


if __name__ == "__main__":
    unittest.main()

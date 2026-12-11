"""Unit tests for drift_veto: high-wind quarantine, smooth down-weighting, and safety arbitration."""

from __future__ import annotations

import math
import unittest

from orchard_uav_sort.drift_veto import DriftVetoService, WindSafetyPolicy
from orchard_uav_sort.plot_intake import PlotCandidate


def _wind_plot(
    code: str,
    *,
    wind_gust_ms: float = 3.0,
    slope_deg: float = 14.0,
    humidity_pct: float = 60.0,
    is_buffer_pad: bool = False,
) -> PlotCandidate:
    return PlotCandidate(
        mission_query_id="M-DRIFT-01",
        plot_code=code,
        ridge_sector="east_gully",
        slope_deg=slope_deg,
        canopy_density_idx=0.65,
        pest_pressure_idx=0.72,
        wind_gust_ms=wind_gust_ms,
        ferry_distance_m=380.0,
        humidity_pct=humidity_pct,
        priority_score=0.75,
        acreage_weight=4.2,
        is_buffer_pad=is_buffer_pad,
        dispatch_ts=1765199000,
    )


class TestDriftVetoService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = DriftVetoService()

    def test_high_wind_exceeding_ceiling_triggers_hard_veto_and_quarantine(self) -> None:
        policy = WindSafetyPolicy(caution_wind_ms=5.5, max_safe_wind_ms=8.5)
        plots = [_wind_plot("CALM-01", wind_gust_ms=2.8), _wind_plot("GALE-01", wind_gust_ms=9.4)]
        report = self.svc.arbitrate_batch(plots, policy=policy)
        self.assertEqual(report.vetoed_count, 1)
        self.assertEqual(report.fleet_flight_clearance, "RESTRICTED")
        verdict = report.verdicts[("M-DRIFT-01", "GALE-01")]
        self.assertTrue(verdict.is_vetoed)
        self.assertEqual(verdict.safety_weight_multiplier, 0.0)
        self.assertIn("gust_exceeds_safety_ceiling", verdict.veto_reason)

        db_recs = self.svc.to_veto_records(report)
        self.assertEqual(len(db_recs), 1)
        self.assertEqual(db_recs[0]["plot_code"], "GALE-01")

    def test_caution_wind_band_applies_deterministic_smooth_downweight(self) -> None:
        policy = WindSafetyPolicy(
            caution_wind_ms=5.0, max_safe_wind_ms=9.0, min_downweight_factor=0.2
        )
        plots = [
            _wind_plot("W-01", wind_gust_ms=6.0),
            _wind_plot("W-02", wind_gust_ms=7.0),
            _wind_plot("W-03", wind_gust_ms=8.0),
        ]
        report = self.svc.arbitrate_batch(plots, policy=policy)
        self.assertEqual(report.vetoed_count, 0)
        self.assertEqual(report.downweighted_count, 3)
        self.assertEqual(report.fleet_flight_clearance, "CAUTION")
        m1 = report.multiplier_for(("M-DRIFT-01", "W-01"))
        m2 = report.multiplier_for(("M-DRIFT-01", "W-02"))
        m3 = report.multiplier_for(("M-DRIFT-01", "W-03"))
        self.assertGreater(m1, m2)
        self.assertGreater(m2, m3)
        self.assertAlmostEqual(m2, 0.6, places=6)

    def test_steep_slope_plus_moderate_gust_triggers_slope_drift_veto(self) -> None:
        policy = WindSafetyPolicy(max_safe_wind_ms=9.0, max_slope_gust_product=200.0)
        steep = _wind_plot("STEEP-01", slope_deg=35.0, wind_gust_ms=6.2)
        report = self.svc.arbitrate_batch([steep], policy=policy)
        v = report.verdicts[("M-DRIFT-01", "STEEP-01")]
        self.assertTrue(v.is_vetoed)
        self.assertEqual(v.safety_weight_multiplier, 0.0)
        self.assertIn("steep_slope_drift_hazard", v.veto_reason)

    def test_anemometer_dropout_sentinel_handled_by_policy(self) -> None:
        dropout = _wind_plot("DROP-01", wind_gust_ms=-999.0)
        nan_drop = _wind_plot("DROP-02", wind_gust_ms=math.nan)

        soft_pol = WindSafetyPolicy(quarantine_on_sensor_dropout=False, sensor_dropout_factor=0.45)
        rep_soft = self.svc.arbitrate_batch([dropout, nan_drop], policy=soft_pol)
        self.assertEqual(rep_soft.sensor_dropout_count, 2)
        self.assertEqual(rep_soft.vetoed_count, 0)
        self.assertEqual(rep_soft.multiplier_for(("M-DRIFT-01", "DROP-01")), 0.45)

        strict_pol = WindSafetyPolicy(quarantine_on_sensor_dropout=True)
        rep_strict = self.svc.arbitrate_batch([dropout], policy=strict_pol)
        self.assertEqual(rep_strict.vetoed_count, 1)
        self.assertTrue(rep_strict.is_vetoed(("M-DRIFT-01", "DROP-01")))

    def test_buffer_pad_plots_ignored_during_baseline_and_arbitration(self) -> None:
        plots = [
            _wind_plot("CALM-01", wind_gust_ms=2.0),
            _wind_plot("CALM-02", wind_gust_ms=2.4),
            _wind_plot("PAD-GALE", wind_gust_ms=19.0, is_buffer_pad=True),
        ]
        report = self.svc.arbitrate_batch(plots)
        self.assertEqual(report.vetoed_count, 0)
        self.assertEqual(report.fleet_flight_clearance, "CLEAR")
        self.assertNotIn(("M-DRIFT-01", "PAD-GALE"), report.verdicts)
        self.assertEqual(report.max_observed_wind_ms, 2.4)

    def test_ridge_funnel_gust_outlier_receives_floor_downweight(self) -> None:
        plots = [
            _wind_plot(f"CALM-{i:02d}", wind_gust_ms=2.0 + 0.05 * i)
            for i in range(8)
        ] + [_wind_plot("FUNNEL-SPIKE", wind_gust_ms=7.2)]
        policy = WindSafetyPolicy(
            caution_wind_ms=5.5,
            max_safe_wind_ms=8.5,
            min_downweight_factor=0.20,
            outlier_mad_sigma=3.0,
        )
        report = self.svc.arbitrate_batch(plots, policy=policy)
        v = report.verdicts[("M-DRIFT-01", "FUNNEL-SPIKE")]
        self.assertFalse(v.is_vetoed)
        self.assertTrue(v.is_downweighted)
        self.assertEqual(v.safety_weight_multiplier, 0.20)
        self.assertEqual(v.veto_reason, "ridge_gust_outlier_downweight")


if __name__ == "__main__":
    unittest.main()

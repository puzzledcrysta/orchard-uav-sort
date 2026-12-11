"""Unit tests for plot_intake: slicing, buffer-pad masking, cutoff filtering, and ridge partitioning."""

from __future__ import annotations

import math
import unittest

from orchard_uav_sort.plot_intake import (
    IntakeWindow,
    PlotCandidate,
    PlotIntakeService,
    build_synthetic_orchard_mission,
)


def _make_plot(
    plot_code: str,
    *,
    mission_query_id: str = "M-INTAKE-01",
    ridge_sector: str = "north_ridge",
    acreage_weight: float = 4.5,
    is_buffer_pad: bool = False,
    dispatch_ts: int = 1765199000,
    priority_score: float = 0.72,
) -> PlotCandidate:
    return PlotCandidate(
        mission_query_id=mission_query_id,
        plot_code=plot_code,
        ridge_sector=ridge_sector,
        slope_deg=16.5,
        canopy_density_idx=0.68,
        pest_pressure_idx=0.74,
        wind_gust_ms=3.2,
        ferry_distance_m=420.0,
        humidity_pct=62.0,
        priority_score=priority_score,
        acreage_weight=acreage_weight,
        is_buffer_pad=is_buffer_pad,
        dispatch_ts=dispatch_ts,
    )


class TestPlotIntakeService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PlotIntakeService()

    def test_buffer_pad_slots_tagged_zero_weight_and_excluded(self) -> None:
        window = IntakeWindow(cutoff_ts=1765200000, micro_batch_size=3)
        plots = [
            _make_plot("NR-001", is_buffer_pad=False, acreage_weight=5.0),
            _make_plot("PAD-001", is_buffer_pad=True, acreage_weight=12.0),
            _make_plot("NR-002", is_buffer_pad=False, acreage_weight=3.0),
        ]
        tagged, counts = self.svc.tag_candidates(plots, window)
        by_code = {t.candidate.plot_code: t for t in tagged}
        self.assertFalse(by_code["PAD-001"].is_active)
        self.assertEqual(by_code["PAD-001"].effective_weight, 0.0)
        self.assertEqual(by_code["PAD-001"].exclusion_reason, "buffer_pad_slot")
        self.assertEqual(counts["active_count"], 2)
        self.assertEqual(counts["buffer_pad_count"], 1)

        active = self.svc.filter_active_candidates(plots, window)
        self.assertEqual([p.plot_code for p in active], ["NR-001", "NR-002"])

    def test_future_dispatch_window_cutoff_drops_future_parcels(self) -> None:
        cutoff = 1765200000
        window = IntakeWindow(cutoff_ts=cutoff, micro_batch_size=2)
        plots = [
            _make_plot("NR-001", dispatch_ts=cutoff - 120),
            _make_plot("NR-002", dispatch_ts=cutoff),
            _make_plot("FUT-003", dispatch_ts=cutoff + 1),
            _make_plot("FUT-004", dispatch_ts=cutoff + 3600),
        ]
        summary = self.svc.slice_micro_batches(plots, window)
        self.assertEqual(summary.active_count, 2)
        self.assertEqual(summary.future_cutoff_count, 2)
        codes = [r.candidate.plot_code for s in summary.slices for r in s.records]
        self.assertEqual(codes, ["NR-001", "NR-002"])

    def test_non_positive_and_non_finite_acreage_excluded(self) -> None:
        window = IntakeWindow(cutoff_ts=1765200000, min_acreage=0.0)
        plots = [
            _make_plot("VALID-01", acreage_weight=2.5),
            _make_plot("ZERO-01", acreage_weight=0.0),
            _make_plot("NEG-01", acreage_weight=-1.2),
            _make_plot("NAN-01", acreage_weight=math.nan),
        ]
        tagged, counts = self.svc.tag_candidates(plots, window)
        self.assertEqual(counts["active_count"], 1)
        self.assertEqual(counts["zero_weight_count"], 3)
        active_codes = [t.candidate.plot_code for t in tagged if t.is_active]
        self.assertEqual(active_codes, ["VALID-01"])

    def test_canonical_deduplication_is_order_independent(self) -> None:
        window = IntakeWindow(cutoff_ts=1765200000)
        p1 = _make_plot("NR-001", dispatch_ts=1765199100, priority_score=0.5)
        p1_dup = _make_plot("NR-001", dispatch_ts=1765199500, priority_score=0.9)
        p2 = _make_plot("NR-002", dispatch_ts=1765199200, priority_score=0.6)

        fwd, c_fwd = self.svc.tag_candidates([p1, p1_dup, p2], window)
        rev, c_rev = self.svc.tag_candidates([p2, p1_dup, p1], window)
        self.assertEqual(c_fwd["duplicate_dropped_count"], 1)
        self.assertEqual(c_rev["duplicate_dropped_count"], 1)
        self.assertEqual(
            [r.candidate.to_dict() for r in fwd],
            [r.candidate.to_dict() for r in rev],
        )

    def test_partition_by_ridge_returns_sorted_sectors_and_keys(self) -> None:
        window = IntakeWindow(cutoff_ts=1765200000, include_buffer_slots=False)
        plots = [
            _make_plot("WS-02", ridge_sector="west_saddle"),
            _make_plot("NR-02", ridge_sector="north_ridge"),
            _make_plot("NR-01", ridge_sector="north_ridge"),
            _make_plot("PAD-99", ridge_sector="east_gully", is_buffer_pad=True),
        ]
        grouped = self.svc.partition_by_ridge(plots, window)
        self.assertEqual(list(grouped.keys()), ["north_ridge", "west_saddle"])
        self.assertEqual(
            [r.candidate.plot_code for r in grouped["north_ridge"]], ["NR-01", "NR-02"]
        )

    def test_synthetic_orchard_mission_determinism_and_serialization(self) -> None:
        m1 = build_synthetic_orchard_mission("SYN-01", count=10, seed=42)
        m2 = build_synthetic_orchard_mission("SYN-01", count=10, seed=42)
        self.assertEqual(len(m1), 13)
        self.assertEqual([p.to_dict() for p in m1], [p.to_dict() for p in m2])
        roundtrip = PlotCandidate.from_dict(m1[0].to_dict())
        self.assertEqual(roundtrip, m1[0])


if __name__ == "__main__":
    unittest.main()

"""Intake filtering, buffer-pad masking, cutoff enforcement, and ridge partitioning."""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

from .contracts import IntakeSummary, IntakeWindow, MicroBatchSlice, PlotCandidate, TaggedPlot


class PlotIntakeService:
    """Deterministic intake filter and micro-batch slicer for orchard spraying zones."""

    def is_future_dispatch(self, candidate: PlotCandidate, cutoff_ts: int | None) -> bool:
        """Return True when a plot belongs to a future dispatch window past cutoff_ts."""
        return cutoff_ts is not None and candidate.dispatch_ts > cutoff_ts

    def _validate_identity(self, candidate: PlotCandidate) -> None:
        if not candidate.mission_query_id or not candidate.mission_query_id.strip():
            raise ValueError("mission_query_id must be non-empty")
        if not candidate.plot_code or not candidate.plot_code.strip():
            raise ValueError("plot_code must be non-empty")

    def tag_single(self, candidate: PlotCandidate, window: IntakeWindow) -> TaggedPlot:
        """Annotate a single parcel with exclusion flags and zeroed pad weight."""
        self._validate_identity(candidate)
        if self.is_future_dispatch(candidate, window.cutoff_ts):
            return TaggedPlot(candidate, False, "future_dispatch_window", 0.0)
        if candidate.is_buffer_pad:
            return TaggedPlot(candidate, False, "buffer_pad_slot", 0.0)
        if not math.isfinite(candidate.acreage_weight) or candidate.acreage_weight <= window.min_acreage:
            return TaggedPlot(candidate, False, "non_positive_acreage", 0.0)
        if not math.isfinite(candidate.priority_score):
            return TaggedPlot(candidate, False, "invalid_priority_score", 0.0)
        return TaggedPlot(candidate, True, "active", float(candidate.acreage_weight))

    def deduplicate_canonical(self, candidates: Iterable[PlotCandidate]) -> tuple[list[PlotCandidate], int]:
        """Deduplicate by canonical (mission_query_id, plot_code) independent of arrival order."""
        ordered = sorted(
            candidates,
            key=lambda c: (c.mission_query_id, c.plot_code, c.is_buffer_pad, c.dispatch_ts, c.ridge_sector),
        )
        unique: list[PlotCandidate] = []
        seen: set[tuple[str, str]] = set()
        dropped = 0
        for item in ordered:
            key = item.canonical_key()
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            unique.append(item)
        return unique, dropped

    def tag_candidates(
        self, candidates: Sequence[PlotCandidate], window: IntakeWindow
    ) -> tuple[list[TaggedPlot], dict[str, int]]:
        """Tag all deduplicated candidates and collect exclusion counts."""
        deduped, dup_dropped = self.deduplicate_canonical(candidates)
        tagged: list[TaggedPlot] = []
        stats = {
            "total_received": len(candidates), "active_count": 0, "buffer_pad_count": 0,
            "future_cutoff_count": 0, "zero_weight_count": 0, "duplicate_dropped_count": dup_dropped,
        }
        for item in deduped:
            rec = self.tag_single(item, window)
            tagged.append(rec)
            if rec.is_active:
                stats["active_count"] += 1
            elif rec.exclusion_reason == "buffer_pad_slot":
                stats["buffer_pad_count"] += 1
            elif rec.exclusion_reason == "future_dispatch_window":
                stats["future_cutoff_count"] += 1
            else:
                stats["zero_weight_count"] += 1
        return tagged, stats

    def filter_active_candidates(self, candidates: Sequence[PlotCandidate], window: IntakeWindow) -> list[PlotCandidate]:
        """Return only active candidates sorted by canonical (mission_query_id, plot_code)."""
        tagged, _ = self.tag_candidates(candidates, window)
        return [rec.candidate for rec in tagged if rec.is_active]

    def slice_micro_batches(self, candidates: Sequence[PlotCandidate], window: IntakeWindow) -> IntakeSummary:
        """Tag candidates and build deterministic micro-batch slices."""
        tagged, stats = self.tag_candidates(candidates, window)
        stream = [
            rec for rec in tagged
            if rec.exclusion_reason != "future_dispatch_window" and (rec.is_active or window.include_buffer_slots)
        ]
        slices: list[MicroBatchSlice] = []
        for idx in range(0, len(stream), window.micro_batch_size):
            chunk = tuple(stream[idx : idx + window.micro_batch_size])
            sectors = sorted({r.candidate.ridge_sector for r in chunk})
            label = sectors[0] if len(sectors) == 1 else "mixed_ridges"
            slices.append(MicroBatchSlice(
                len(slices), label, chunk,
                sum(1 for r in chunk if r.is_active),
                sum(1 for r in chunk if r.exclusion_reason == "buffer_pad_slot"),
                0,
            ))
        return IntakeSummary(
            stats["total_received"], stats["active_count"], stats["buffer_pad_count"],
            stats["future_cutoff_count"], stats["zero_weight_count"], stats["duplicate_dropped_count"], tuple(slices),
        )

    def partition_by_ridge(
        self, candidates: Sequence[PlotCandidate], window: IntakeWindow
    ) -> dict[str, list[TaggedPlot]]:
        """Group active and optional buffer plots deterministically by ridge sector."""
        tagged, _ = self.tag_candidates(candidates, window)
        grouped: dict[str, list[TaggedPlot]] = {}
        for rec in tagged:
            if rec.exclusion_reason == "future_dispatch_window":
                continue
            if not rec.is_active and not window.include_buffer_slots:
                continue
            grouped.setdefault(rec.candidate.ridge_sector or "default_ridge", []).append(rec)
        return {sec: sorted(grouped[sec], key=lambda r: r.candidate.canonical_key()) for sec in sorted(grouped)}


def build_synthetic_orchard_mission(
    mission_query_id: str = "MISSION-HILL-01",
    count: int = 16,
    seed: int = 202611,
    include_pads: bool = True,
    include_future: bool = True,
    cutoff_ts: int = 1765200000,
) -> list[PlotCandidate]:
    """Generate deterministic hillside orchard spraying candidates for tests and CLI."""
    rng = random.Random(seed)
    ridges = ("north_ridge", "south_terrace", "east_gully", "west_saddle")
    plots: list[PlotCandidate] = []
    for idx in range(count):
        ridge = ridges[idx % len(ridges)]
        slope, canopy, pest = round(rng.uniform(5.0, 34.0), 3), round(rng.uniform(0.30, 0.92), 4), round(rng.uniform(0.15, 0.96), 4)
        wind = round(rng.uniform(8.9, 10.6), 3) if idx % 11 == 9 else round(rng.uniform(1.2, 7.8), 3)
        ferry, humidity, acreage = round(rng.uniform(180.0, 1420.0), 2), round(rng.uniform(38.0, 86.0), 2), round(rng.uniform(1.8, 12.5), 3)
        score = round(0.60 * pest + 0.30 * canopy - 0.012 * slope - 0.045 * wind - 0.00018 * ferry + 0.002 * humidity, 5)
        plots.append(PlotCandidate(
            mission_query_id, f"{ridge[:2].upper()}-{idx + 1:03d}", slope, canopy, pest, wind,
            ferry, humidity, score, acreage, False, cutoff_ts - (idx * 60), ridge,
        ))
    if include_pads:
        for pad_idx in range(2):
            plots.append(PlotCandidate(
                mission_query_id, f"BUF-PAD-{pad_idx + 1:02d}", 42.0, 0.99, 0.99, 1.0,
                50.0, 60.0, 9.99, 15.0, True, cutoff_ts - 30, ridges[pad_idx],
            ))
    if include_future:
        plots.append(PlotCandidate(
            mission_query_id, "FUT-901", 8.0, 0.95, 0.98, 1.1,
            100.0, 65.0, 4.5, 9.5, False, cutoff_ts + 3600, "north_ridge",
        ))
    return plots

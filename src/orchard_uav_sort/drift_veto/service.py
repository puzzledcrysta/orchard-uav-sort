"""Spray-drift wind-gust outlier detection, down-weighting, and flight-safety arbitration."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Any, Sequence

from orchard_uav_sort.plot_intake import PlotCandidate

from .contracts import DriftArbitrationReport, PlotDriftVerdict, WindSafetyPolicy

_QUANT = Decimal("0.00000001")


def _qfloat(value: float) -> float:
    return float(Decimal(str(value)).quantize(_QUANT, rounding=ROUND_HALF_EVEN))


class DriftVetoService:
    """Deterministic flight-safety arbitrator for hillside orchard spraying zones."""

    def is_anemometer_dropout(self, wind_gust_ms: float, policy: WindSafetyPolicy | None = None) -> bool:
        cfg = policy or WindSafetyPolicy()
        return (not math.isfinite(wind_gust_ms)) or wind_gust_ms <= cfg.anemometer_sentinel_floor or wind_gust_ms < 0.0

    def _compute_robust_wind_baseline(
        self, candidates: Sequence[PlotCandidate], policy: WindSafetyPolicy
    ) -> tuple[float, float, float]:
        """Compute order-invariant median, MAD, and max observed valid wind gust."""
        valid = sorted(
            float(c.wind_gust_ms) for c in candidates
            if not c.is_buffer_pad and math.isfinite(c.acreage_weight) and c.acreage_weight > 0.0
            and not self.is_anemometer_dropout(c.wind_gust_ms, policy)
        )
        if not valid:
            return 0.0, 0.0, 0.0
        n, mid = len(valid), len(valid) // 2
        median = valid[mid] if n % 2 == 1 else 0.5 * (valid[mid - 1] + valid[mid])
        devs = sorted(abs(w - median) for w in valid)
        mad = devs[mid] if n % 2 == 1 else 0.5 * (devs[mid - 1] + devs[mid])
        return _qfloat(median), _qfloat(mad), _qfloat(valid[-1])

    def compute_drift_risk_index(self, candidate: PlotCandidate, policy: WindSafetyPolicy | None = None) -> float:
        """Estimate dimensionless spray-drift hazard from wind, slope, and low humidity."""
        cfg = policy or WindSafetyPolicy()
        if self.is_anemometer_dropout(candidate.wind_gust_ms, cfg):
            return 0.5
        wind_ratio = max(0.0, candidate.wind_gust_ms / cfg.max_safe_wind_ms)
        slope_factor = max(0.0, candidate.slope_deg if math.isfinite(candidate.slope_deg) else 0.0) / 45.0
        hum = candidate.humidity_pct if math.isfinite(candidate.humidity_pct) else 50.0
        dry_pen = max(0.0, (cfg.min_humidity_pct - hum) / cfg.min_humidity_pct) if hum < cfg.min_humidity_pct else 0.0
        return _qfloat(min(2.0, max(0.0, 0.70 * wind_ratio + 0.20 * slope_factor + 0.10 * dry_pen)))

    def evaluate_plot(
        self,
        candidate: PlotCandidate,
        policy: WindSafetyPolicy | None = None,
        median_wind_ms: float = 0.0,
        mad_wind_ms: float = 0.0,
    ) -> PlotDriftVerdict:
        """Arbitrate flight safety and effective weight multiplier for one parcel."""
        cfg = policy or WindSafetyPolicy()
        risk = self.compute_drift_risk_index(candidate, cfg)
        base_args = (candidate.mission_query_id, candidate.plot_code, candidate.ridge_sector)

        if self.is_anemometer_dropout(candidate.wind_gust_ms, cfg):
            reported_w = float(candidate.wind_gust_ms) if math.isfinite(candidate.wind_gust_ms) else cfg.anemometer_sentinel_floor
            if cfg.quarantine_on_sensor_dropout:
                return PlotDriftVerdict(*base_args, reported_w, True, False, True, 0.0, risk, "anemometer_sensor_dropout")
            return PlotDriftVerdict(
                *base_args, reported_w, False, True, True,
                _qfloat(cfg.sensor_dropout_factor), risk, "anemometer_dropout_caution_weight",
            )

        gust = float(candidate.wind_gust_ms)
        slope = candidate.slope_deg if math.isfinite(candidate.slope_deg) else 0.0
        if gust > cfg.max_safe_wind_ms:
            return PlotDriftVerdict(
                *base_args, gust, True, False, False, 0.0, risk,
                f"gust_exceeds_safety_ceiling:{gust:.2f}>{cfg.max_safe_wind_ms:.2f}",
            )
        if slope > 0.0 and (slope * gust) > cfg.max_slope_gust_product:
            return PlotDriftVerdict(
                *base_args, gust, True, False, False, 0.0, risk,
                f"steep_slope_drift_hazard:{slope * gust:.1f}>{cfg.max_slope_gust_product:.1f}",
            )

        robust_scale = max(mad_wind_ms * 1.4826, 0.35)
        is_outlier = gust > cfg.caution_wind_ms and (gust - median_wind_ms) > (cfg.outlier_mad_sigma * robust_scale)
        if gust > cfg.caution_wind_ms:
            frac = min(1.0, max(0.0, (gust - cfg.caution_wind_ms) / (cfg.max_safe_wind_ms - cfg.caution_wind_ms)))
            mult = 1.0 - frac * (1.0 - cfg.min_downweight_factor)
            if is_outlier:
                mult = min(mult, cfg.min_downweight_factor)
            reason = "ridge_gust_outlier_downweight" if is_outlier else "caution_wind_band_downweight"
            return PlotDriftVerdict(*base_args, gust, False, True, False, _qfloat(mult), risk, reason)

        return PlotDriftVerdict(*base_args, gust, False, False, False, 1.0, risk, "clear")

    def arbitrate_batch(
        self, candidates: Sequence[PlotCandidate], policy: WindSafetyPolicy | None = None
    ) -> DriftArbitrationReport:
        """Evaluate all active non-pad plots in canonical key order."""
        cfg = policy or WindSafetyPolicy()
        median_w, mad_w, max_w = self._compute_robust_wind_baseline(candidates, cfg)
        verdicts: dict[tuple[str, str], PlotDriftVerdict] = {}
        vetoed = downweighted = dropouts = 0
        for item in sorted(candidates, key=lambda c: c.canonical_key()):
            if item.is_buffer_pad or not math.isfinite(item.acreage_weight) or item.acreage_weight <= 0.0:
                continue
            v = self.evaluate_plot(item, policy=cfg, median_wind_ms=median_w, mad_wind_ms=mad_w)
            verdicts[v.canonical_key()] = v
            vetoed += int(v.is_vetoed)
            downweighted += int(v.is_downweighted)
            dropouts += int(v.is_sensor_dropout)
        clearance = "RESTRICTED" if vetoed > 0 else ("CAUTION" if (downweighted > 0 or dropouts > 0) else "CLEAR")
        return DriftArbitrationReport(verdicts, vetoed, downweighted, dropouts, max_w, median_w, clearance)

    def to_veto_records(self, report: DriftArbitrationReport) -> list[dict[str, Any]]:
        """Extract database-ready dictionaries for all quarantined/vetoed plots."""
        return [
            {
                "mission_query_id": report.verdicts[k].mission_query_id,
                "plot_code": report.verdicts[k].plot_code,
                "ridge_sector": report.verdicts[k].ridge_sector,
                "wind_gust_ms": report.verdicts[k].wind_gust_ms,
                "veto_reason": report.verdicts[k].veto_reason,
                "quarantine_weight": report.verdicts[k].safety_weight_multiplier,
            }
            for k in sorted(report.verdicts)
            if report.verdicts[k].is_vetoed
        ]

"""Deterministic exact-precision micro-batch and ridge-sharded reduction service."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Context, Decimal, ROUND_HALF_EVEN
from typing import Mapping, Sequence

from orchard_uav_sort.drift_veto import DriftArbitrationReport
from orchard_uav_sort.plot_intake import FEATURE_NAMES, PlotCandidate
from orchard_uav_sort.slope_norm import FeatureStat, NormalizationConfig, NormalizedPlot, SlopeNormService

from .contracts import FIXED_SCALE, TICK_QUANT, ReducedBatchResult, RidgeShardSummary, ShardAccumulator, ShardFeatureMoment

_DEC_CTX = Context(prec=38, rounding=ROUND_HALF_EVEN)
_SCALE_DEC = Decimal(FIXED_SCALE)


def _dec(value: float) -> Decimal:
    return _DEC_CTX.create_decimal_from_float(float(value))


def _to_ticks(value: Decimal) -> int:
    return int(_DEC_CTX.multiply(value, _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def _from_ticks(ticks: int) -> Decimal:
    return _DEC_CTX.divide(Decimal(ticks), _SCALE_DEC)


def _qfloat(value: Decimal) -> float:
    return float(value.quantize(TICK_QUANT, rounding=ROUND_HALF_EVEN))


class CanopyAggService:
    """Guarantees bit-exact reduction across single-plot, micro-batch, full, shuffled, and sharded paths."""

    def __init__(self, norm_service: SlopeNormService | None = None) -> None:
        self._norm = norm_service or SlopeNormService()

    def compute_shard_feature_moments(
        self,
        candidates: Sequence[PlotCandidate],
        config: NormalizationConfig | None = None,
        weight_multipliers: Mapping[tuple[str, str], float] | None = None,
    ) -> dict[str, ShardFeatureMoment]:
        """Compute associative shifted moments for one shard or micro-batch slice."""
        cfg = config or NormalizationConfig()
        active_items = [
            c for c in candidates
            if not c.is_buffer_pad and math.isfinite(c.acreage_weight) and c.acreage_weight > 0.0
        ]
        moments: dict[str, ShardFeatureMoment] = {}
        for fname in FEATURE_NAMES:
            valid: list[tuple[Decimal, Decimal]] = []
            dropouts = 0
            for item in active_items:
                mult = 1.0 if weight_multipliers is None else float(weight_multipliers.get(item.canonical_key(), 1.0))
                if not math.isfinite(mult) or mult <= 0.0:
                    continue
                val = item.feature_map()[fname]
                if self._norm.is_sentinel_or_invalid(fname, val, cfg):
                    dropouts += 1
                    continue
                valid.append((_dec(val), _DEC_CTX.multiply(_dec(item.acreage_weight), _dec(mult))))
            if not valid:
                moments[fname] = ShardFeatureMoment(fname, 0, dropouts, Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"))
                continue
            anchor = min(v[0] for v in valid)
            sum_w = sum_wd = sum_wd2 = Decimal("0")
            for x_dec, w_dec in valid:
                d = _DEC_CTX.subtract(x_dec, anchor)
                sum_w = _DEC_CTX.add(sum_w, w_dec)
                sum_wd = _DEC_CTX.add(sum_wd, _DEC_CTX.multiply(w_dec, d))
                sum_wd2 = _DEC_CTX.add(sum_wd2, _DEC_CTX.multiply(w_dec, _DEC_CTX.multiply(d, d)))
            moments[fname] = ShardFeatureMoment(fname, len(valid), dropouts, anchor, sum_w, sum_wd, sum_wd2)
        return moments

    def merge_feature_moments(
        self, shard_moments: Sequence[Mapping[str, ShardFeatureMoment]], config: NormalizationConfig | None = None
    ) -> dict[str, FeatureStat]:
        """Exact shift-invariant parallel merge of feature moments across shards."""
        cfg = config or NormalizationConfig()
        merged_stats: dict[str, FeatureStat] = {}
        for fname in FEATURE_NAMES:
            non_empty = [m[fname] for m in shard_moments if m[fname].valid_count > 0]
            total_dropouts = sum(m[fname].dropout_count for m in shard_moments)
            if not non_empty:
                merged_stats[fname] = FeatureStat(fname, 0.0, 0.0, 0.0, 0.0, 0, 0.0, total_dropouts, True)
                continue
            global_anchor = min(m.anchor for m in non_empty)
            total_count = 0
            total_w = total_wd = total_wd2 = Decimal("0")
            for m in non_empty:
                shift = _DEC_CTX.subtract(m.anchor, global_anchor)
                s1 = _DEC_CTX.add(m.sum_wd, _DEC_CTX.multiply(m.sum_w, shift))
                s2 = _DEC_CTX.add(
                    _DEC_CTX.add(m.sum_wd2, _DEC_CTX.multiply(Decimal("2"), _DEC_CTX.multiply(shift, m.sum_wd))),
                    _DEC_CTX.multiply(m.sum_w, _DEC_CTX.multiply(shift, shift)),
                )
                total_count += m.valid_count
                total_w = _DEC_CTX.add(total_w, m.sum_w)
                total_wd = _DEC_CTX.add(total_wd, s1)
                total_wd2 = _DEC_CTX.add(total_wd2, s2)
            mean_delta = _DEC_CTX.divide(total_wd, total_w)
            mean_abs = _DEC_CTX.add(global_anchor, mean_delta)
            var = _DEC_CTX.subtract(_DEC_CTX.divide(total_wd2, total_w), _DEC_CTX.multiply(mean_delta, mean_delta))
            std_dec = Decimal("0") if var <= Decimal("0") else _DEC_CTX.sqrt(var)
            is_zero = float(std_dec) < cfg.zero_var_floor
            merged_stats[fname] = FeatureStat(
                fname, _qfloat(mean_abs), 0.0 if is_zero else _qfloat(std_dec),
                _qfloat(global_anchor), _qfloat(mean_delta), total_count, _qfloat(total_w), total_dropouts, is_zero,
            )
        return merged_stats

    def predict_score_exact(
        self, z_features: Mapping[str, float], weights: Mapping[str, float], bias: float
    ) -> Decimal:
        """Compute canonical linear priority prediction in fixed sorted feature order."""
        acc = _dec(bias)
        for fname in FEATURE_NAMES:
            acc = _DEC_CTX.add(acc, _DEC_CTX.multiply(_dec(weights.get(fname, 0.0)), _dec(z_features.get(fname, 0.0))))
        return acc

    def accumulate_shard(
        self,
        normalized_plots: Sequence[NormalizedPlot],
        weights: Mapping[str, float],
        bias: float,
        *,
        shard_label: str = "shard",
        drift_report: DriftArbitrationReport | None = None,
    ) -> ShardAccumulator:
        """Reduce one slice or ridge shard into exact integer-tick gradient accumulators."""
        active_count = pad_skipped = vetoed_skipped = 0
        weight_sum_t = loss_sum_t = grad_b_t = 0
        grad_w_t = {f: 0 for f in FEATURE_NAMES}
        weighted_z_t = {f: 0 for f in FEATURE_NAMES}
        ridge_mut: dict[str, list[int]] = {}
        keys: list[tuple[str, str]] = []

        for plot in sorted(normalized_plots, key=lambda p: p.canonical_key()):
            key = plot.canonical_key()
            is_vetoed = drift_report is not None and drift_report.is_vetoed(key)
            if is_vetoed:
                vetoed_skipped += 1
                continue
            if plot.candidate.is_buffer_pad or not plot.is_active or plot.effective_weight <= 0.0:
                pad_skipped += 1
                continue
            w_dec = _dec(plot.effective_weight)
            pred_dec = self.predict_score_exact(plot.z_features, weights, bias)
            err_dec = _DEC_CTX.subtract(pred_dec, _dec(plot.candidate.priority_score))
            err_w = _DEC_CTX.multiply(w_dec, err_dec)
            loss_dec = _DEC_CTX.multiply(Decimal("0.5"), _DEC_CTX.multiply(err_w, err_dec))

            w_t, l_t, gb_t = _to_ticks(w_dec), _to_ticks(loss_dec), _to_ticks(err_w)
            pred_t = _to_ticks(_DEC_CTX.multiply(w_dec, pred_dec))
            active_count += 1
            weight_sum_t += w_t
            loss_sum_t += l_t
            grad_b_t += gb_t
            keys.append(key)
            for fname in FEATURE_NAMES:
                z_dec = _dec(plot.z_features[fname])
                grad_w_t[fname] += _to_ticks(_DEC_CTX.multiply(err_w, z_dec))
                weighted_z_t[fname] += _to_ticks(_DEC_CTX.multiply(w_dec, z_dec))
            bucket = ridge_mut.setdefault(plot.candidate.ridge_sector or "default_ridge", [0, 0, 0, 0, 0])
            for idx, delta in enumerate((1, w_t, pred_t, gb_t, l_t)):
                bucket[idx] += delta

        return ShardAccumulator(
            shard_label, active_count, pad_skipped, vetoed_skipped, weight_sum_t, loss_sum_t,
            grad_b_t, grad_w_t, weighted_z_t, {k: tuple(v) for k, v in sorted(ridge_mut.items())}, tuple(sorted(keys)),
        )

    def merge_accumulators(self, accumulators: Sequence[ShardAccumulator]) -> ShardAccumulator:
        """Associatively and commutatively combine exact integer-tick shard accumulators."""
        active = pad = veto = w_t = l_t = gb_t = 0
        gw_t = {f: 0 for f in FEATURE_NAMES}
        wz_t = {f: 0 for f in FEATURE_NAMES}
        ridge_mut: dict[str, list[int]] = {}
        keys: list[tuple[str, str]] = []
        for acc in accumulators:
            active += acc.active_count
            pad += acc.pad_skipped_count
            veto += acc.vetoed_skipped_count
            w_t += acc.weight_sum_ticks
            l_t += acc.weighted_loss_ticks
            gb_t += acc.grad_b_ticks
            for f in FEATURE_NAMES:
                gw_t[f] += acc.grad_w_ticks.get(f, 0)
                wz_t[f] += acc.weighted_z_ticks.get(f, 0)
            for sector, b in acc.ridge_buckets.items():
                cur = ridge_mut.setdefault(sector, [0, 0, 0, 0, 0])
                for idx in range(5):
                    cur[idx] += b[idx]
            keys.extend(acc.canonical_keys)
        return ShardAccumulator(
            "merged", active, pad, veto, w_t, l_t, gb_t, gw_t, wz_t,
            {k: tuple(v) for k, v in sorted(ridge_mut.items())}, tuple(sorted(keys)),
        )

    def finalize_reduction(self, merged: ShardAccumulator) -> ReducedBatchResult:
        """Convert merged integer ticks into normalized gradients and a canonical SHA-256 digest."""
        if merged.weight_sum_ticks <= 0 or merged.active_count <= 0:
            zeros = {f: 0.0 for f in FEATURE_NAMES}
            raw = json.dumps({"active_count": 0, "grad_bias": "0.000000000000", "keys": []}, sort_keys=True, separators=(",", ":")).encode()
            return ReducedBatchResult(0, merged.pad_skipped_count, merged.vetoed_skipped_count, 0.0, 0.0,
                                      zeros, 0.0, dict(zeros), (), (), hashlib.sha256(raw).hexdigest())
        denom = _from_ticks(merged.weight_sum_ticks)
        mean_loss = _qfloat(_DEC_CTX.divide(_from_ticks(merged.weighted_loss_ticks), denom))
        grad_bias = _qfloat(_DEC_CTX.divide(_from_ticks(merged.grad_b_ticks), denom))
        grad_w = {f: _qfloat(_DEC_CTX.divide(_from_ticks(merged.grad_w_ticks[f]), denom)) for f in FEATURE_NAMES}
        mean_z = {f: _qfloat(_DEC_CTX.divide(_from_ticks(merged.weighted_z_ticks[f]), denom)) for f in FEATURE_NAMES}
        ridge_summaries = tuple(
            RidgeShardSummary(
                sector, cnt, _qfloat(_from_ticks(wt)),
                _qfloat(_DEC_CTX.divide(_from_ticks(pt), _from_ticks(wt) if wt > 0 else Decimal("1"))),
                _qfloat(_DEC_CTX.divide(_from_ticks(rt), _from_ticks(wt) if wt > 0 else Decimal("1"))),
                _qfloat(_DEC_CTX.divide(_from_ticks(lt), _from_ticks(wt) if wt > 0 else Decimal("1"))),
            )
            for sector, (cnt, wt, pt, rt, lt) in sorted(merged.ridge_buckets.items())
        )
        digest_obj = {
            "active_count": merged.active_count,
            "total_weight": f"{_qfloat(denom):.12f}",
            "mean_loss": f"{mean_loss:.12f}",
            "grad_bias": f"{grad_bias:.12f}",
            "grad_weights": {f: f"{grad_w[f]:.12f}" for f in FEATURE_NAMES},
            "keys": [list(k) for k in merged.canonical_keys],
        }
        digest = hashlib.sha256(json.dumps(digest_obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return ReducedBatchResult(
            merged.active_count, merged.pad_skipped_count, merged.vetoed_skipped_count, _qfloat(denom),
            mean_loss, grad_w, grad_bias, mean_z, ridge_summaries, merged.canonical_keys, digest,
        )

"""Shift-invariant standardization, anemometer sentinel isolation, and zero-variance guard."""

from __future__ import annotations

import math
from decimal import Context, Decimal, ROUND_HALF_EVEN
from typing import Mapping, Sequence

from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore, FleetWeightVersion
from orchard_uav_sort.plot_intake import FEATURE_NAMES, PlotCandidate

from .contracts import FeatureStat, NormalizationBundle, NormalizationConfig, NormalizedPlot


def _to_dec(value: float, ctx: Context) -> Decimal:
    return ctx.create_decimal_from_float(float(value))


class SlopeNormService:
    """Computes shift-invariant weighted z-scores with sentinel isolation and active weight pinning."""

    def is_sentinel_or_invalid(
        self, feature_name: str, value: float, config: NormalizationConfig | None = None
    ) -> bool:
        """Detect NaN/Inf on any feature and anemometer dropout sentinels on wind_gust_ms."""
        cfg = config or NormalizationConfig()
        if not math.isfinite(value):
            return True
        return feature_name == "wind_gust_ms" and (value <= cfg.anemometer_sentinel_floor or value < 0.0)

    def load_active_weight_vector(self, store: FleetCheckpointStore) -> FleetWeightVersion:
        """Read the currently pinned active ranking weight version from fleet_ckpt."""
        return store.get_active_version()

    def compute_feature_stats(
        self,
        candidates: Sequence[PlotCandidate],
        config: NormalizationConfig | None = None,
        weight_multipliers: Mapping[tuple[str, str], float] | None = None,
    ) -> dict[str, FeatureStat]:
        """Compute canonical, shifted two-pass weighted mean and std for every feature."""
        cfg = config or NormalizationConfig()
        ctx = Context(prec=cfg.decimal_precision, rounding=ROUND_HALF_EVEN)
        quant = Decimal(cfg.quant_step)
        active = sorted(
            (c for c in candidates if not c.is_buffer_pad and math.isfinite(c.acreage_weight) and c.acreage_weight > 0.0),
            key=lambda c: c.canonical_key(),
        )
        stats: dict[str, FeatureStat] = {}
        for fname in FEATURE_NAMES:
            pairs: list[tuple[Decimal, Decimal]] = []
            dropouts = 0
            for item in active:
                mult = 1.0 if weight_multipliers is None else float(weight_multipliers.get(item.canonical_key(), 1.0))
                if not math.isfinite(mult) or mult <= 0.0:
                    continue
                val = item.feature_map()[fname]
                if self.is_sentinel_or_invalid(fname, val, cfg):
                    dropouts += 1
                    continue
                pairs.append((_to_dec(val, ctx), _to_dec(item.acreage_weight, ctx) * _to_dec(mult, ctx)))
            if not pairs:
                stats[fname] = FeatureStat(fname, 0.0, 0.0, 0.0, 0.0, 0, 0.0, dropouts, True)
                continue

            anchor = pairs[0][0]
            sum_w = sum_wd = Decimal("0")
            for x_dec, w_dec in pairs:
                sum_w = ctx.add(sum_w, w_dec)
                sum_wd = ctx.add(sum_wd, ctx.multiply(w_dec, ctx.subtract(x_dec, anchor)))
            mean_delta = ctx.divide(sum_wd, sum_w)
            mean_abs = ctx.add(anchor, mean_delta)

            sum_w_sq = Decimal("0")
            for x_dec, w_dec in pairs:
                c_val = ctx.subtract(ctx.subtract(x_dec, anchor), mean_delta)
                sum_w_sq = ctx.add(sum_w_sq, ctx.multiply(w_dec, ctx.multiply(c_val, c_val)))
            var = ctx.divide(sum_w_sq, sum_w)
            std_dec = Decimal("0") if var <= Decimal("0") else ctx.sqrt(var)
            is_zero = float(std_dec) < cfg.zero_var_floor
            stats[fname] = FeatureStat(
                fname,
                float(mean_abs.quantize(quant, rounding=ROUND_HALF_EVEN)),
                0.0 if is_zero else float(std_dec.quantize(quant, rounding=ROUND_HALF_EVEN)),
                float(anchor.quantize(quant, rounding=ROUND_HALF_EVEN)),
                float(mean_delta.quantize(quant, rounding=ROUND_HALF_EVEN)),
                len(pairs),
                float(sum_w.quantize(quant, rounding=ROUND_HALF_EVEN)),
                dropouts,
                is_zero,
            )
        return stats

    def normalize_plot(
        self,
        candidate: PlotCandidate,
        stats: Mapping[str, FeatureStat],
        config: NormalizationConfig | None = None,
        weight_multiplier: float = 1.0,
    ) -> NormalizedPlot:
        """Normalize a single plot using shift-invariant centered differences."""
        cfg = config or NormalizationConfig()
        ctx = Context(prec=cfg.decimal_precision, rounding=ROUND_HALF_EVEN)
        quant = Decimal(cfg.quant_step)
        if (
            candidate.is_buffer_pad
            or not math.isfinite(candidate.acreage_weight)
            or candidate.acreage_weight <= 0.0
            or not math.isfinite(weight_multiplier)
            or weight_multiplier <= 0.0
        ):
            return NormalizedPlot(candidate, {f: 0.0 for f in FEATURE_NAMES}, 0.0, (), False)

        fmap = candidate.feature_map()
        z_out: dict[str, float] = {}
        sanitized: list[str] = []
        for fname in FEATURE_NAMES:
            raw_val, st = fmap[fname], stats[fname]
            if self.is_sentinel_or_invalid(fname, raw_val, cfg):
                z_out[fname] = 0.0
                sanitized.append(fname)
                continue
            if st.is_zero_variance or st.std < cfg.zero_var_floor:
                z_out[fname] = 0.0
                continue
            shifted_x = ctx.subtract(_to_dec(raw_val, ctx), _to_dec(st.anchor_offset, ctx))
            centered = ctx.subtract(shifted_x, _to_dec(st.mean_delta, ctx))
            z_val = float(ctx.divide(centered, _to_dec(st.std, ctx)).quantize(quant, rounding=ROUND_HALF_EVEN))
            z_out[fname] = max(-cfg.clip_z_abs, min(cfg.clip_z_abs, z_val))

        eff_w = float(ctx.multiply(_to_dec(candidate.acreage_weight, ctx), _to_dec(weight_multiplier, ctx)).quantize(quant, rounding=ROUND_HALF_EVEN))
        return NormalizedPlot(candidate, z_out, eff_w, tuple(sanitized), True)

    def normalize_mission(
        self,
        candidates: Sequence[PlotCandidate],
        store: FleetCheckpointStore,
        config: NormalizationConfig | None = None,
        weight_multipliers: Mapping[tuple[str, str], float] | None = None,
    ) -> NormalizationBundle:
        """Compute mission feature statistics, pin active weights, and normalize all plots."""
        cfg = config or NormalizationConfig()
        active_ver = self.load_active_weight_vector(store)
        stats = self.compute_feature_stats(candidates, config=cfg, weight_multipliers=weight_multipliers)
        normalized = tuple(
            self.normalize_plot(
                item, stats, config=cfg,
                weight_multiplier=1.0 if weight_multipliers is None else float(weight_multipliers.get(item.canonical_key(), 1.0)),
            )
            for item in sorted(candidates, key=lambda c: c.canonical_key())
        )
        return NormalizationBundle(
            stats, normalized, active_ver.version, dict(active_ver.weights),
            active_ver.bias, active_ver.step_index, active_ver.learning_rate,
        )

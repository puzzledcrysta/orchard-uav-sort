"""Ranking gradient clipping, step decay update, and deterministic top-K sortie zone sorting."""

from __future__ import annotations

import hashlib
import json
import random
from decimal import Context, Decimal, ROUND_HALF_EVEN
from typing import Mapping, Sequence

from orchard_uav_sort.canopy_agg import CanopyAggService, ReducedBatchResult, ShardAccumulator
from orchard_uav_sort.drift_veto import DriftArbitrationReport, DriftVetoService, WindSafetyPolicy
from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore, FleetWeightVersion
from orchard_uav_sort.plot_intake import FEATURE_NAMES, IntakeWindow, PlotCandidate, PlotIntakeService
from orchard_uav_sort.slope_norm import FeatureStat, NormalizationConfig, NormalizedPlot, SlopeNormService

from .contracts import EXECUTION_MODES, GradientClipResult, RankPolicy, RankedSortieZone, SortieRankingResult

_CTX = Context(prec=34, rounding=ROUND_HALF_EVEN)
_QUANT = Decimal("0.000000000001")
_SCORE_QUANT = Decimal("0.0000000001")


def _dec(v: float) -> Decimal:
    return _CTX.create_decimal_from_float(float(v))


def _q12(v: Decimal) -> float:
    return float(v.quantize(_QUANT, rounding=ROUND_HALF_EVEN))


def _q10(v: Decimal) -> float:
    return float(v.quantize(_SCORE_QUANT, rounding=ROUND_HALF_EVEN))


class SortieRankService:
    """Executes deterministic 5-mode orchard spraying zone ranking and gradient step updates."""

    def __init__(
        self,
        intake_service: PlotIntakeService | None = None,
        drift_service: DriftVetoService | None = None,
        norm_service: SlopeNormService | None = None,
        agg_service: CanopyAggService | None = None,
    ) -> None:
        self._intake = intake_service or PlotIntakeService()
        self._drift = drift_service or DriftVetoService()
        self._norm = norm_service or SlopeNormService()
        self._agg = agg_service or CanopyAggService(self._norm)

    def compute_decayed_learning_rate(self, base_lr: float, step_index: int, policy: RankPolicy) -> float:
        """Compute deterministic inverse-time decayed learning rate for the given step."""
        denom = _CTX.add(Decimal("1"), _CTX.multiply(_dec(policy.lr_decay_rate), Decimal(max(0, step_index))))
        decayed = _CTX.divide(_dec(base_lr), denom)
        floor_dec = _dec(policy.min_learning_rate)
        return _q12(decayed if decayed >= floor_dec else floor_dec)

    def clip_gradient_vector(
        self, grad_weights: Mapping[str, float], grad_bias: float, max_grad_norm: float
    ) -> GradientClipResult:
        """Apply single post-reduction global L2 norm clipping to the full gradient vector."""
        sq_sum = _CTX.multiply(_dec(grad_bias), _dec(grad_bias))
        for fname in FEATURE_NAMES:
            gv = _dec(grad_weights.get(fname, 0.0))
            sq_sum = _CTX.add(sq_sum, _CTX.multiply(gv, gv))
        raw_norm = Decimal("0") if sq_sum <= Decimal("0") else _CTX.sqrt(sq_sum)
        max_dec = _dec(max_grad_norm)
        if raw_norm > max_dec and raw_norm > Decimal("0"):
            scale, clipped, clipped_norm = _CTX.divide(max_dec, raw_norm), True, max_dec
        else:
            scale, clipped, clipped_norm = Decimal("1"), False, raw_norm
        clipped_w = {f: _q12(_CTX.multiply(_dec(grad_weights.get(f, 0.0)), scale)) for f in FEATURE_NAMES}
        clipped_b = _q12(_CTX.multiply(_dec(grad_bias), scale))
        return GradientClipResult(clipped_w, clipped_b, _q12(raw_norm), _q12(clipped_norm), clipped, _q12(scale))

    def apply_weight_step(
        self, base_version: FleetWeightVersion, reduction: ReducedBatchResult, policy: RankPolicy
    ) -> tuple[dict[str, float], float, GradientClipResult, float, int]:
        """Clip reduced gradients once and apply decayed SGD + L2 step update."""
        eff_lr = self.compute_decayed_learning_rate(base_version.learning_rate, base_version.step_index, policy)
        if reduction.active_count <= 0:
            clip = self.clip_gradient_vector({f: 0.0 for f in FEATURE_NAMES}, 0.0, policy.max_grad_norm)
            return dict(base_version.weights), base_version.bias, clip, eff_lr, base_version.step_index
        clip = self.clip_gradient_vector(reduction.grad_weights, reduction.grad_bias, policy.max_grad_norm)
        lr_dec, wd_dec = _dec(eff_lr), _dec(policy.l2_weight_decay)
        new_weights: dict[str, float] = {}
        for fname in FEATURE_NAMES:
            w_old = _dec(base_version.weights.get(fname, 0.0))
            reg_g = _CTX.add(_dec(clip.clipped_grad_weights[fname]), _CTX.multiply(wd_dec, w_old))
            new_weights[fname] = _q12(_CTX.subtract(w_old, _CTX.multiply(lr_dec, reg_g)))
        b_new = _q12(_CTX.subtract(_dec(base_version.bias), _CTX.multiply(lr_dec, _dec(clip.clipped_grad_bias))))
        return new_weights, b_new, clip, eff_lr, base_version.step_index + 1

    def _partition_for_mode(
        self, candidates: Sequence[PlotCandidate], execution_mode: str, micro_batch_size: int, shuffle_seed: int
    ) -> list[tuple[str, list[PlotCandidate]]]:
        if execution_mode not in EXECUTION_MODES:
            raise ValueError(f"unsupported execution_mode: {execution_mode}")
        items = list(candidates)
        if execution_mode == "shuffled":
            random.Random(shuffle_seed).shuffle(items)
            return [(f"shuf_{i // micro_batch_size}", items[i : i + micro_batch_size])
                    for i in range(0, len(items), micro_batch_size)] or [("shuf_0", [])]
        if execution_mode == "single_plot":
            return [(f"single_{i}", [it]) for i, it in enumerate(items)] or [("single_0", [])]
        if execution_mode == "micro_batch":
            return [(f"micro_{i // micro_batch_size}", items[i : i + micro_batch_size])
                    for i in range(0, len(items), micro_batch_size)] or [("micro_0", [])]
        if execution_mode == "ridge_sharded":
            by_ridge: dict[str, list[PlotCandidate]] = {}
            for it in items:
                by_ridge.setdefault(it.ridge_sector or "default_ridge", []).append(it)
            return [(f"ridge:{k}", by_ridge[k]) for k in sorted(by_ridge)] or [("ridge:empty", [])]
        return [("full_0", items)]

    def rank_zones_deterministic(
        self,
        normalized_plots: Sequence[NormalizedPlot],
        weights: Mapping[str, float],
        bias: float,
        drift_report: DriftArbitrationReport,
        policy: RankPolicy,
    ) -> tuple[tuple[RankedSortieZone, ...], tuple[RankedSortieZone, ...], tuple[str, ...]]:
        """Score eligible non-vetoed plots and sort with strict deterministic tie-breaking."""
        rows: list[tuple[float, str, str, dict[str, object]]] = []
        vetoed: list[str] = []
        for plot in sorted(normalized_plots, key=lambda p: p.canonical_key()):
            key = plot.canonical_key()
            verdict = drift_report.verdicts.get(key)
            if verdict is not None and verdict.is_vetoed:
                vetoed.append(plot.candidate.plot_code)
                continue
            if plot.candidate.is_buffer_pad or not plot.is_active or plot.effective_weight <= 0.0:
                continue
            mult = verdict.safety_weight_multiplier if verdict is not None else 1.0
            reason = verdict.veto_reason if verdict is not None else "clear"
            raw_dec = self._agg.predict_score_exact(plot.z_features, weights, bias)
            raw_s, final_s = _q10(raw_dec), _q10(_CTX.multiply(raw_dec, _dec(mult)))
            rows.append((-final_s, plot.candidate.plot_code, plot.candidate.mission_query_id, {
                "mission_query_id": plot.candidate.mission_query_id, "plot_code": plot.candidate.plot_code,
                "ridge_sector": plot.candidate.ridge_sector, "raw_priority_score": raw_s,
                "safety_multiplier": mult, "final_priority_score": final_s,
                "acreage_weight": plot.candidate.acreage_weight, "wind_gust_ms": plot.candidate.wind_gust_ms,
                "veto_reason": reason,
            }))
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        ranked = tuple(
            RankedSortieZone(
                rank=idx, mission_query_id=str(info["mission_query_id"]), plot_code=str(info["plot_code"]),
                ridge_sector=str(info["ridge_sector"]), raw_priority_score=float(info["raw_priority_score"]),
                safety_multiplier=float(info["safety_multiplier"]), final_priority_score=float(info["final_priority_score"]),
                acreage_weight=float(info["acreage_weight"]), wind_gust_ms=float(info["wind_gust_ms"]),
                veto_reason=str(info["veto_reason"]),
            )
            for idx, (_, _, _, info) in enumerate(rows, start=1)
        )
        return ranked, ranked[: policy.top_k], tuple(sorted(set(vetoed)))

    def compute_ranking_digest(
        self,
        ranked_zones: Sequence[RankedSortieZone],
        updated_weights: Mapping[str, float],
        updated_bias: float,
        reduction_digest: str,
    ) -> str:
        """Compute canonical SHA-256 digest of ranked zones and updated weight state."""
        payload = {
            "reduction_digest": reduction_digest,
            "updated_bias": f"{updated_bias:.12f}",
            "updated_weights": {f: f"{updated_weights[f]:.12f}" for f in FEATURE_NAMES},
            "ranked_zones": [
                {"rank": z.rank, "mission_query_id": z.mission_query_id,
                 "plot_code": z.plot_code, "final_priority_score": f"{z.final_priority_score:.10f}"}
                for z in ranked_zones
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def execute_mission_ranking(
        self,
        candidates: Sequence[PlotCandidate],
        store: FleetCheckpointStore,
        *,
        window: IntakeWindow | None = None,
        wind_policy: WindSafetyPolicy | None = None,
        norm_config: NormalizationConfig | None = None,
        rank_policy: RankPolicy | None = None,
        execution_mode: str = "micro_batch",
        shuffle_seed: int = 17,
    ) -> SortieRankingResult:
        """Run end-to-end intake, safety arbitration, sharded reduction, weight update, and ranking."""
        win, wpol, ncfg, rpol = (
            window or IntakeWindow(), wind_policy or WindSafetyPolicy(),
            norm_config or NormalizationConfig(), rank_policy or RankPolicy(),
        )
        active_ver = self._norm.load_active_weight_vector(store)
        tagged, intake_counts = self._intake.tag_candidates(candidates, win)
        eligible = [rec.candidate for rec in tagged if rec.exclusion_reason != "future_dispatch_window"]
        mission_id = eligible[0].mission_query_id if eligible else (
            candidates[0].mission_query_id if candidates else "EMPTY-MISSION"
        )
        drift_report = self._drift.arbitrate_batch(eligible, policy=wpol)
        mults = {k: v.safety_weight_multiplier for k, v in drift_report.verdicts.items()}
        shards = self._partition_for_mode(eligible, execution_mode, win.micro_batch_size, shuffle_seed)
        feature_stats: dict[str, FeatureStat] = self._agg.merge_feature_moments(
            [self._agg.compute_shard_feature_moments(ch, config=ncfg, weight_multipliers=mults) for _, ch in shards],
            config=ncfg,
        )
        shard_accs: list[ShardAccumulator] = []
        all_norm: list[NormalizedPlot] = []
        for label, chunk in shards:
            c_norm = [self._norm.normalize_plot(c, feature_stats, config=ncfg, weight_multiplier=mults.get(c.canonical_key(), 1.0)) for c in chunk]
            all_norm.extend(c_norm)
            shard_accs.append(self._agg.accumulate_shard(c_norm, active_ver.weights, active_ver.bias, shard_label=label, drift_report=drift_report))
        reduction = self._agg.finalize_reduction(self._agg.merge_accumulators(shard_accs))
        upd_w, upd_b, clip_res, eff_lr, next_step = self.apply_weight_step(active_ver, reduction, rpol)
        ranked, top_k, vetoed_codes = self.rank_zones_deterministic(all_norm, upd_w, upd_b, drift_report, rpol)
        r_digest = self.compute_ranking_digest(ranked, upd_w, upd_b, reduction.reduction_digest)
        return SortieRankingResult(
            mission_id, execution_mode, active_ver.version, next_step, eff_lr, clip_res,
            upd_w, upd_b, ranked, top_k, vetoed_codes, reduction, feature_stats, intake_counts, drift_report, r_digest,
        )

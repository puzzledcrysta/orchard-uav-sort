"""Pre/post-commit reconciliation digest verification, cross-ridge telemetry, and mission holds."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping, Sequence

from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore, FleetWeightVersion
from orchard_uav_sort.plot_intake import FEATURE_NAMES
from orchard_uav_sort.sortie_rank import RankedSortieZone, SortieRankingResult

from .contracts import AuditThresholds, CrossRidgeTelemetry, ZoneAuditVerdict


class ZoneAuditService:
    """Audits ranking parity digests and cross-ridge dispersion before and after persistence."""

    def _build_canonical_digest(
        self,
        *,
        mission_query_id: str,
        reduction_digest: str,
        weights: Mapping[str, float],
        bias: float,
        step_index: int,
        ranked_zones: Sequence[RankedSortieZone],
        vetoed_plot_codes: Sequence[str],
    ) -> str:
        payload = {
            "mission_query_id": mission_query_id,
            "reduction_digest": reduction_digest,
            "step_index": int(step_index),
            "bias": f"{float(bias):.12f}",
            "weights": {f: f"{float(weights[f]):.12f}" for f in FEATURE_NAMES},
            "ranked_zones": [
                {"rank": z.rank, "plot_code": z.plot_code, "score": f"{z.final_priority_score:.10f}"}
                for z in ranked_zones
            ],
            "vetoed_plot_codes": sorted(vetoed_plot_codes),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def compute_priority_reconciliation_digest(self, result: SortieRankingResult) -> str:
        """Compute canonical SHA-256 reconciliation digest from an in-memory ranking result."""
        return self._build_canonical_digest(
            mission_query_id=result.mission_query_id,
            reduction_digest=result.reduction.reduction_digest,
            weights=result.updated_weights,
            bias=result.updated_bias,
            step_index=result.next_step_index,
            ranked_zones=result.ranked_zones,
            vetoed_plot_codes=result.vetoed_plot_codes,
        )

    def measure_cross_ridge_telemetry(
        self, result: SortieRankingResult, thresholds: AuditThresholds | None = None
    ) -> CrossRidgeTelemetry:
        """Measure score and residual spread across ridge sectors and detect anomalous drift."""
        cfg = thresholds or AuditThresholds()
        summaries = result.reduction.ridge_summaries
        anomalies: list[str] = []
        if not summaries:
            score_spread = residual_spread = max_loss = 0.0
        else:
            scores = [s.mean_predicted_score for s in summaries]
            residuals = [s.mean_residual for s in summaries]
            score_spread = round(max(scores) - min(scores), 10)
            residual_spread = round(max(residuals) - min(residuals), 10)
            max_loss = round(max(s.weighted_loss for s in summaries), 10)

        total_eval = result.reduction.active_count + len(result.vetoed_plot_codes)
        veto_ratio = round(len(result.vetoed_plot_codes) / total_eval, 6) if total_eval > 0 else 0.0

        if score_spread > cfg.max_cross_ridge_score_spread:
            anomalies.append(f"cross_ridge_score_spread:{score_spread:.4f}>{cfg.max_cross_ridge_score_spread:.4f}")
        if residual_spread > cfg.max_cross_ridge_residual_spread:
            anomalies.append(f"cross_ridge_residual_spread:{residual_spread:.4f}>{cfg.max_cross_ridge_residual_spread:.4f}")
        if veto_ratio > cfg.max_veto_ratio:
            anomalies.append(f"excessive_wind_veto_ratio:{veto_ratio:.4f}>{cfg.max_veto_ratio:.4f}")
        if max_loss > cfg.max_weighted_loss:
            anomalies.append(f"ridge_weighted_loss_spike:{max_loss:.4f}>{cfg.max_weighted_loss:.4f}")
        if result.reduction.active_count == 0:
            anomalies.append("no_active_sprayable_plots")

        return CrossRidgeTelemetry(len(summaries), score_spread, residual_spread, max_loss, veto_ratio, tuple(anomalies))

    def evaluate_pre_commit(
        self, result: SortieRankingResult, thresholds: AuditThresholds | None = None
    ) -> tuple[str, CrossRidgeTelemetry, tuple[str, ...]]:
        """Produce pre-commit digest, telemetry snapshot, and any hold triggers."""
        pre_digest = self.compute_priority_reconciliation_digest(result)
        telemetry = self.measure_cross_ridge_telemetry(result, thresholds=thresholds)
        return pre_digest, telemetry, telemetry.anomalies

    def verify_post_commit_parity(
        self, pre_result: SortieRankingResult, persisted_version: FleetWeightVersion, pre_digest: str
    ) -> tuple[str, bool]:
        """Recompute reconciliation digest from persisted SQLite weights and check exact parity."""
        post_digest = self._build_canonical_digest(
            mission_query_id=pre_result.mission_query_id,
            reduction_digest=pre_result.reduction.reduction_digest,
            weights=persisted_version.weights,
            bias=persisted_version.bias,
            step_index=persisted_version.step_index,
            ranked_zones=pre_result.ranked_zones,
            vetoed_plot_codes=pre_result.vetoed_plot_codes,
        )
        return post_digest, (post_digest == pre_digest)

    def _extract_veto_payloads(self, result: SortieRankingResult) -> list[dict[str, object]]:
        return [
            {
                "mission_query_id": result.drift_report.verdicts[k].mission_query_id,
                "plot_code": result.drift_report.verdicts[k].plot_code,
                "ridge_sector": result.drift_report.verdicts[k].ridge_sector,
                "wind_gust_ms": result.drift_report.verdicts[k].wind_gust_ms,
                "veto_reason": result.drift_report.verdicts[k].veto_reason,
                "quarantine_weight": result.drift_report.verdicts[k].safety_weight_multiplier,
            }
            for k in sorted(result.drift_report.verdicts)
            if result.drift_report.verdicts[k].is_vetoed
        ]

    def audit_and_commit_mission(
        self,
        result: SortieRankingResult,
        store: FleetCheckpointStore,
        *,
        idempotency_key: str,
        expected_version: int | None = None,
        thresholds: AuditThresholds | None = None,
        allow_commit_on_hold: bool = False,
    ) -> ZoneAuditVerdict:
        """Audit cross-ridge drift, commit atomically to fleet_ckpt, and verify post-commit parity."""
        cfg = thresholds or AuditThresholds()
        pre_digest, telemetry, hold_reasons = self.evaluate_pre_commit(result, thresholds=cfg)
        if hold_reasons and not allow_commit_on_hold:
            return ZoneAuditVerdict(
                result.mission_query_id, pre_digest, pre_digest, True, None, False, "HOLD", hold_reasons, telemetry
            )

        exp_ver = result.base_weight_version if expected_version is None else int(expected_version)
        persisted_ver, commit_rec, replayed = store.commit_version_update(
            idempotency_key=idempotency_key,
            mission_query_id=result.mission_query_id,
            expected_version=exp_ver,
            new_weights=result.updated_weights,
            new_bias=result.updated_bias,
            new_step_index=result.next_step_index,
            learning_rate=result.effective_learning_rate,
            active_plot_count=result.reduction.active_count,
            pre_commit_digest=pre_digest,
            post_commit_digest=pre_digest,
            feature_means={f: result.feature_stats[f].mean for f in FEATURE_NAMES},
            feature_stds={f: result.feature_stats[f].std for f in FEATURE_NAMES},
            vetoed_plots=self._extract_veto_payloads(result),
            checkpoint_status="HOLD" if hold_reasons else "COMMITTED",
            payload_summary={"ranking_digest": result.ranking_digest, "telemetry": telemetry.to_dict()},
        )
        post_digest, parity_ok = self.verify_post_commit_parity(result, persisted_ver, pre_digest)
        reasons = list(hold_reasons)
        if cfg.require_exact_digest_match and not parity_ok and not replayed:
            reasons.append("post_commit_digest_mismatch")
        status = "REPLAYED" if replayed else ("HOLD" if reasons else "APPROVED")
        return ZoneAuditVerdict(
            result.mission_query_id, pre_digest,
            commit_rec.reconciliation_digest if replayed else post_digest,
            True if replayed else parity_ok, persisted_ver.version, replayed, status, tuple(reasons), telemetry,
        )

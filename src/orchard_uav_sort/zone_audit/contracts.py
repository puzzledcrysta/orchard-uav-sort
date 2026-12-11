"""Contracts for pre/post-commit priority reconciliation and cross-ridge drift telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AuditThresholds:
    """Safety and parity thresholds for cross-ridge telemetry and mission hold decisions."""

    max_cross_ridge_score_spread: float = 3.0
    max_cross_ridge_residual_spread: float = 2.5
    max_veto_ratio: float = 0.60
    max_weighted_loss: float = 25.0
    require_exact_digest_match: bool = True

    def __post_init__(self) -> None:
        if self.max_cross_ridge_score_spread <= 0.0:
            raise ValueError("max_cross_ridge_score_spread must be positive")
        if self.max_cross_ridge_residual_spread <= 0.0:
            raise ValueError("max_cross_ridge_residual_spread must be positive")
        if not (0.0 < self.max_veto_ratio <= 1.0):
            raise ValueError("max_veto_ratio must be in (0, 1]")


@dataclass(frozen=True)
class CrossRidgeTelemetry:
    """Dispersion and flight-safety telemetry across orchard ridge sectors."""

    ridge_count: int
    score_spread: float
    residual_spread: float
    max_ridge_loss: float
    veto_ratio: float
    anomalies: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ridge_count": self.ridge_count,
            "score_spread": self.score_spread,
            "residual_spread": self.residual_spread,
            "max_ridge_loss": self.max_ridge_loss,
            "veto_ratio": self.veto_ratio,
            "anomalies": list(self.anomalies),
        }


@dataclass(frozen=True)
class ZoneAuditVerdict:
    """Final audit verdict combining reconciliation digest parity and mission hold state."""

    mission_query_id: str
    pre_commit_digest: str
    post_commit_digest: str
    digests_match: bool
    committed_version: int | None
    replayed_commit: bool
    mission_status: str
    hold_reasons: tuple[str, ...]
    telemetry: CrossRidgeTelemetry

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_query_id": self.mission_query_id,
            "pre_commit_digest": self.pre_commit_digest,
            "post_commit_digest": self.post_commit_digest,
            "digests_match": self.digests_match,
            "committed_version": self.committed_version,
            "replayed_commit": self.replayed_commit,
            "mission_status": self.mission_status,
            "hold_reasons": list(self.hold_reasons),
            "telemetry": self.telemetry.to_dict(),
        }

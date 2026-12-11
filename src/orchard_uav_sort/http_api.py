"""Pure-stdlib ThreadingHTTPServer API and direct-dispatch handler for orchard_uav_sort."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from orchard_uav_sort.drift_veto import WindSafetyPolicy
from orchard_uav_sort.fleet_ckpt import (
    CapacityQuotaError,
    FleetCheckpointStore,
    OptimisticLockError,
    VersionNotFoundError,
)
from orchard_uav_sort.plot_intake import IntakeWindow, PlotCandidate
from orchard_uav_sort.sortie_rank import EXECUTION_MODES, RankPolicy, SortieRankService
from orchard_uav_sort.sortie_schedule import SortieCapacityPolicy, SortieScheduleService
from orchard_uav_sort.zone_audit import AuditThresholds, ZoneAuditService

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active weight version probe"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route list"},
    {"method": "POST", "path": "/api/orchard/sort", "summary": "Deterministic micro-batch ranking and optional commit"},
    {"method": "POST", "path": "/api/orchard/schedule", "summary": "Capacity-constrained sortie planning and atomic shift booking"},
    {"method": "GET", "path": "/api/orchard/shift", "summary": "Inspect shift quota ledger and confirmed sortie bookings"},
    {"method": "GET", "path": "/api/orchard/versions", "summary": "List ranking weight versions and checkpoints"},
    {"method": "POST", "path": "/api/orchard/rollback", "summary": "Atomically roll back active ranking weights"},
    {"method": "GET", "path": "/api/orchard/audit", "summary": "Inspect recent commits and vetoed plots"},
)


def _capacity_policy_from_payload(payload: dict[str, Any]) -> SortieCapacityPolicy:
    raw = payload.get("capacity") if isinstance(payload.get("capacity"), dict) else payload
    volume_quota = raw.get("shift_volume_quota_l")
    duration_quota = raw.get("shift_duration_quota_min")
    return SortieCapacityPolicy(
        tank_capacity_l=float(raw.get("tank_capacity_l", 20.0)),
        endurance_min=float(raw.get("endurance_min", 25.0)),
        liters_per_acre=float(raw.get("liters_per_acre", 1.2)),
        minutes_per_acre=float(raw.get("minutes_per_acre", 0.9)),
        ferry_speed_m_per_s=float(raw.get("ferry_speed_m_per_s", 8.0)),
        sortie_overhead_min=float(raw.get("sortie_overhead_min", 2.0)),
        max_sorties_per_shift=int(raw.get("max_sorties_per_shift", 16)),
        shift_volume_quota_l=None if volume_quota is None else float(volume_quota),
        shift_duration_quota_min=None if duration_quota is None else float(duration_quota),
        deadline_guard_s=int(raw.get("deadline_guard_s", 0)),
        next_shift_gap_s=int(raw.get("next_shift_gap_s", 1800)),
    )


class OrchardHttpApplication:
    """Stateless JSON router bound to a FleetCheckpointStore and ranking/audit services."""

    def __init__(self, store: FleetCheckpointStore) -> None:
        self.store = store
        self.rank_service = SortieRankService()
        self.audit_service = ZoneAuditService()
        self.schedule_service = SortieScheduleService(store)

    def _parse_json_body(self, body_bytes: bytes | None) -> dict[str, Any]:
        if not body_bytes:
            return {}
        try:
            parsed = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def _handle_sort(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            return HTTPStatus.BAD_REQUEST, {"error": "candidates must be a non-empty JSON list"}
        mode = str(payload.get("execution_mode", "micro_batch"))
        if mode not in EXECUTION_MODES:
            return HTTPStatus.BAD_REQUEST, {"error": f"execution_mode must be one of {list(EXECUTION_MODES)}"}

        candidates = [PlotCandidate.from_dict(item) for item in raw_candidates]
        cutoff_raw = payload.get("cutoff_ts")
        window = IntakeWindow(None if cutoff_raw is None else int(cutoff_raw), micro_batch_size=int(payload.get("micro_batch_size", 4)))
        rank_policy = RankPolicy(top_k=int(payload.get("top_k", 5)), max_grad_norm=float(payload.get("max_grad_norm", 1.0)))
        wind_policy = WindSafetyPolicy(
            caution_wind_ms=float(payload.get("caution_wind_ms", 5.5)),
            max_safe_wind_ms=float(payload.get("max_safe_wind_ms", 8.5)),
        )
        result = self.rank_service.execute_mission_ranking(
            candidates, self.store, window=window, wind_policy=wind_policy, rank_policy=rank_policy, execution_mode=mode
        )
        response: dict[str, Any] = {
            "ranking": result.to_summary_dict(),
            "ridge_summaries": [r.to_dict() for r in result.reduction.ridge_summaries],
            "flight_clearance": result.drift_report.fleet_flight_clearance,
        }
        if bool(payload.get("commit", False)):
            idem_key = str(payload.get("idempotency_key") or f"api:{result.mission_query_id}:v{result.base_weight_version}")
            exp_ver = payload.get("expected_version")
            thresholds = AuditThresholds(
                max_cross_ridge_score_spread=float(payload.get("max_cross_ridge_score_spread", 3.5)),
                max_cross_ridge_residual_spread=float(payload.get("max_cross_ridge_residual_spread", 3.0)),
                max_veto_ratio=float(payload.get("max_veto_ratio", 0.65)),
            )
            verdict = self.audit_service.audit_and_commit_mission(
                result, self.store, idempotency_key=idem_key,
                expected_version=None if exp_ver is None else int(exp_ver), thresholds=thresholds,
            )
            response["audit"] = verdict.to_dict()
        else:
            pre_digest, telemetry, hold_reasons = self.audit_service.evaluate_pre_commit(result)
            response["audit"] = {
                "mission_status": "HOLD" if hold_reasons else "PREVIEW",
                "pre_commit_digest": pre_digest,
                "hold_reasons": list(hold_reasons),
                "telemetry": telemetry.to_dict(),
            }
        return HTTPStatus.OK, response

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_version" not in payload:
            return HTTPStatus.BAD_REQUEST, {"error": "target_version is required"}
        exp_active = payload.get("expected_active_version")
        restored = self.store.rollback_to_version(
            int(payload["target_version"]),
            reason=str(payload.get("reason", "api_rollback")),
            expected_active_version=None if exp_active is None else int(exp_active),
        )
        return HTTPStatus.OK, {"status": "rolled_back", "active_version": restored.to_dict()}

    def _handle_schedule(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            return HTTPStatus.BAD_REQUEST, {"error": "candidates must be a non-empty JSON list"}
        mode = str(payload.get("execution_mode", "micro_batch"))
        if mode not in EXECUTION_MODES:
            return HTTPStatus.BAD_REQUEST, {"error": f"execution_mode must be one of {list(EXECUTION_MODES)}"}

        candidates = [PlotCandidate.from_dict(item) for item in raw_candidates]
        cutoff_raw = payload.get("cutoff_ts")
        window = IntakeWindow(None if cutoff_raw is None else int(cutoff_raw),
                              micro_batch_size=int(payload.get("micro_batch_size", 4)))
        rank_policy = RankPolicy(top_k=int(payload.get("top_k", len(candidates))),
                                 max_grad_norm=float(payload.get("max_grad_norm", 1.0)))
        policy = _capacity_policy_from_payload(payload)
        shift_id = str(payload.get("shift_id", "SHIFT-1"))
        team_id = str(payload.get("team_id", "TEAM-1"))
        now_raw = payload.get("now_ts")
        now_ts = None if now_raw is None else int(now_raw)

        result = self.rank_service.execute_mission_ranking(
            candidates, self.store, window=window, rank_policy=rank_policy, execution_mode=mode
        )
        plan = self.schedule_service.plan_schedule(
            result.ranked_zones, candidates, policy, shift_id=shift_id, now_ts=now_ts
        )
        response: dict[str, Any] = {
            "ranking": result.to_summary_dict(),
            "schedule": plan.to_dict(),
        }
        if bool(payload.get("confirm", False)):
            confirmation = self.schedule_service.confirm_shift_plan(
                plan, self.store, team_id=team_id,
                weight_version=result.base_weight_version, shift_id=shift_id,
                allow_partial=payload.get("allow_partial", True),
            )
            response["confirmation"] = confirmation.to_dict()
        return HTTPStatus.OK, response

    def _handle_shift(self, shift_id: str | None) -> tuple[int, dict[str, Any]]:
        ledger = self.store.get_shift_ledger(shift_id) if shift_id else None
        bookings = self.store.list_sortie_bookings(shift_id=shift_id)
        return HTTPStatus.OK, {
            "shift_id": shift_id,
            "ledger": None if ledger is None else ledger.to_dict(),
            "bookings": [b.to_dict() for b in bookings],
            "active_bookings": [b.to_dict() for b in bookings if b.status == "ACTIVE"],
        }

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes | None = None) -> tuple[int, dict[str, Any]]:
        """Direct in-process request dispatcher for both ThreadingHTTPServer and unit tests."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper = method.upper()
        try:
            if upper == "GET" and path == "/healthz":
                active = self.store.get_active_version()
                return HTTPStatus.OK, {"status": "ok", "service": "orchard_uav_sort",
                                       "active_version": active.version, "step_index": active.step_index}
            if upper == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}
            if upper == "GET" and path == "/api/orchard/versions":
                lim = int(query.get("limit", ["20"])[0])
                return HTTPStatus.OK, {
                    "active_version": self.store.get_active_version().to_dict(),
                    "versions": [v.to_dict() for v in self.store.list_versions(limit=lim)],
                    "checkpoints": [c.to_dict() for c in self.store.list_checkpoints(limit=lim)],
                }
            if upper == "GET" and path == "/api/orchard/audit":
                lim = int(query.get("limit", ["50"])[0])
                mid = query.get("mission_query_id", [None])[0]
                return HTTPStatus.OK, {
                    "active_version": self.store.get_active_version().version,
                    "commits": [c.to_dict() for c in self.store.list_commits(limit=lim)],
                    "vetoed_plots": [v.to_dict() for v in self.store.list_vetoed_plots(mission_query_id=mid, limit=lim)],
                }
            if upper == "GET" and path == "/api/orchard/shift":
                return self._handle_shift(query.get("shift_id", [None])[0])
            if upper == "POST" and path == "/api/orchard/sort":
                return self._handle_sort(self._parse_json_body(body_bytes))
            if upper == "POST" and path == "/api/orchard/schedule":
                return self._handle_schedule(self._parse_json_body(body_bytes))
            if upper == "POST" and path == "/api/orchard/rollback":
                return self._handle_rollback(self._parse_json_body(body_bytes))
            return HTTPStatus.NOT_FOUND, {"error": f"route not found: {upper} {path}"}
        except CapacityQuotaError as exc:
            return HTTPStatus.CONFLICT, {
                "error": str(exc), "code": "shift_capacity_exceeded",
                "shift_id": exc.shift_id, "declined_sorties": list(exc.declined_sorties),
            }
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "optimistic_lock_conflict"}
        except VersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "code": "version_not_found"}
        except (ValueError, KeyError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "bad_request"}


def create_server(
    host: str = "127.0.0.1", port: int = 18494, db_path: str | None = None
) -> tuple[ThreadingHTTPServer, OrchardHttpApplication]:
    """Create a configured ThreadingHTTPServer bound to an OrchardHttpApplication."""
    store = FleetCheckpointStore(db_path or os.environ.get("ORCHARD_DB_PATH", ":memory:"))
    app = OrchardHttpApplication(store)

    class _OrchardRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._send_json(*app.dispatch("GET", self.path, None))

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            self._send_json(*app.dispatch("POST", self.path, body))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, int(port)), _OrchardRequestHandler), app

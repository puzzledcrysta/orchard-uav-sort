"""SQLite WAL persistence store for fleet weights, sortie checkpoints, and veto records."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    DEFAULT_FEATURE_WEIGHTS,
    CommitRecord,
    FleetWeightVersion,
    OptimisticLockError,
    RollbackIsolationError,
    SortieCheckpoint,
    VersionNotFoundError,
    VetoedPlotRecord,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fleet_weight_versions (
    version INTEGER PRIMARY KEY, parent_version INTEGER NOT NULL, weights_json TEXT NOT NULL,
    bias REAL NOT NULL, step_index INTEGER NOT NULL, learning_rate REAL NOT NULL,
    is_active INTEGER NOT NULL CHECK (is_active IN (0, 1)), mission_query_id TEXT NOT NULL,
    commit_digest TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sortie_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, mission_query_id TEXT NOT NULL,
    weight_version INTEGER NOT NULL, active_plot_count INTEGER NOT NULL,
    pre_commit_digest TEXT NOT NULL, post_commit_digest TEXT NOT NULL,
    feature_means_json TEXT NOT NULL, feature_stds_json TEXT NOT NULL,
    status TEXT NOT NULL, created_at TEXT NOT NULL,
    FOREIGN KEY (weight_version) REFERENCES fleet_weight_versions(version)
);
CREATE TABLE IF NOT EXISTS mission_commit_log (
    idempotency_key TEXT PRIMARY KEY, mission_query_id TEXT NOT NULL,
    expected_version INTEGER NOT NULL, new_version INTEGER NOT NULL,
    reconciliation_digest TEXT NOT NULL, status TEXT NOT NULL,
    payload_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vetoed_plots (
    id INTEGER PRIMARY KEY AUTOINCREMENT, mission_query_id TEXT NOT NULL,
    plot_code TEXT NOT NULL, ridge_sector TEXT NOT NULL, wind_gust_ms REAL NOT NULL,
    veto_reason TEXT NOT NULL, quarantine_weight REAL NOT NULL, recorded_at TEXT NOT NULL
);
"""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _weight_digest(weights: dict[str, float], bias: float, step_index: int) -> str:
    canonical = {
        "weights": {k: f"{float(weights[k]):.12f}" for k in sorted(weights)},
        "bias": f"{float(bias):.12f}",
        "step_index": int(step_index),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class FleetCheckpointStore:
    """Thread-safe SQLite WAL repository for versioned weights and mission commits."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
                self._conn.execute(f"PRAGMA {pragma}")
            self._conn.executescript(SCHEMA_SQL)
            cnt = int(self._conn.execute("SELECT COUNT(*) FROM fleet_weight_versions").fetchone()[0])
            if cnt == 0:
                now = _utc_now_iso()
                self._conn.execute(
                    "INSERT INTO fleet_weight_versions VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (1, 0, json.dumps(DEFAULT_FEATURE_WEIGHTS, sort_keys=True), 0.5, 0, 0.05, 1,
                     "BOOTSTRAP", _weight_digest(DEFAULT_FEATURE_WEIGHTS, 0.5, 0), now),
                )

    def _row_to_version(self, r: sqlite3.Row) -> FleetWeightVersion:
        return FleetWeightVersion(
            version=int(r["version"]), parent_version=int(r["parent_version"]),
            weights={k: float(v) for k, v in json.loads(r["weights_json"]).items()},
            bias=float(r["bias"]), step_index=int(r["step_index"]), learning_rate=float(r["learning_rate"]),
            is_active=bool(r["is_active"]), mission_query_id=str(r["mission_query_id"]),
            commit_digest=str(r["commit_digest"]), created_at=str(r["created_at"]),
        )

    def _row_to_commit(self, r: sqlite3.Row) -> CommitRecord:
        return CommitRecord(
            idempotency_key=str(r["idempotency_key"]), mission_query_id=str(r["mission_query_id"]),
            expected_version=int(r["expected_version"]), new_version=int(r["new_version"]),
            reconciliation_digest=str(r["reconciliation_digest"]), status=str(r["status"]),
            payload_json=str(r["payload_json"]), created_at=str(r["created_at"]),
        )

    def get_active_version(self) -> FleetWeightVersion:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM fleet_weight_versions WHERE is_active = 1").fetchall()
            if len(rows) != 1:
                raise RollbackIsolationError(f"expected 1 active version, found {len(rows)}")
            return self._row_to_version(rows[0])

    def get_version(self, version: int) -> FleetWeightVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM fleet_weight_versions WHERE version = ?", (int(version),)).fetchone()
            if row is None:
                raise VersionNotFoundError(f"weight version {version} not found")
            return self._row_to_version(row)

    def list_versions(self, limit: int = 50) -> list[FleetWeightVersion]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM fleet_weight_versions ORDER BY version DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
            return [self._row_to_version(r) for r in rows]

    def commit_version_update(
        self,
        *,
        idempotency_key: str,
        mission_query_id: str,
        expected_version: int,
        new_weights: dict[str, float],
        new_bias: float,
        new_step_index: int,
        learning_rate: float,
        active_plot_count: int,
        pre_commit_digest: str,
        post_commit_digest: str,
        feature_means: dict[str, float],
        feature_stds: dict[str, float],
        vetoed_plots: Sequence[dict[str, Any]] = (),
        checkpoint_status: str = "COMMITTED",
        payload_summary: dict[str, Any] | None = None,
    ) -> tuple[FleetWeightVersion, CommitRecord, bool]:
        """Atomically persist a new weight version with CAS and idempotency guarantees."""
        if not idempotency_key or not idempotency_key.strip():
            raise ValueError("idempotency_key must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM mission_commit_log WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    rec = self._row_to_commit(existing)
                    return self.get_version(rec.new_version), rec, True

                active_row = self._conn.execute("SELECT version FROM fleet_weight_versions WHERE is_active = 1").fetchone()
                if active_row is None:
                    raise RollbackIsolationError("no active weight version found")
                current_active = int(active_row["version"])
                if current_active != int(expected_version):
                    raise OptimisticLockError(f"expected active version {expected_version}, actual {current_active}")

                next_version = int(self._conn.execute("SELECT COALESCE(MAX(version),0) FROM fleet_weight_versions").fetchone()[0]) + 1
                now = _utc_now_iso()
                w_sorted = {k: float(new_weights[k]) for k in sorted(new_weights)}
                payload_json = json.dumps(payload_summary or {}, sort_keys=True)

                self._conn.execute("UPDATE fleet_weight_versions SET is_active = 0")
                self._conn.execute(
                    "INSERT INTO fleet_weight_versions VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (next_version, current_active, json.dumps(w_sorted, sort_keys=True), float(new_bias),
                     int(new_step_index), float(learning_rate), 1, mission_query_id,
                     _weight_digest(w_sorted, new_bias, new_step_index), now),
                )
                self._conn.execute(
                    "INSERT INTO sortie_checkpoints (mission_query_id,weight_version,active_plot_count,"
                    "pre_commit_digest,post_commit_digest,feature_means_json,feature_stds_json,status,created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (mission_query_id, next_version, int(active_plot_count), pre_commit_digest, post_commit_digest,
                     json.dumps(feature_means, sort_keys=True), json.dumps(feature_stds, sort_keys=True), checkpoint_status, now),
                )
                self._conn.execute(
                    "INSERT INTO mission_commit_log VALUES (?,?,?,?,?,?,?,?)",
                    (idempotency_key, mission_query_id, int(expected_version), next_version,
                     post_commit_digest, checkpoint_status, payload_json, now),
                )
                for vp in vetoed_plots:
                    self._conn.execute(
                        "INSERT INTO vetoed_plots (mission_query_id,plot_code,ridge_sector,wind_gust_ms,"
                        "veto_reason,quarantine_weight,recorded_at) VALUES (?,?,?,?,?,?,?)",
                        (str(vp.get("mission_query_id", mission_query_id)), str(vp["plot_code"]),
                         str(vp.get("ridge_sector", "default_ridge")), float(vp["wind_gust_ms"]),
                         str(vp["veto_reason"]), float(vp.get("quarantine_weight", 0.0)), now),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            rec = CommitRecord(idempotency_key, mission_query_id, int(expected_version), next_version,
                               post_commit_digest, checkpoint_status, payload_json, now)
            return self.get_version(next_version), rec, False

    def rollback_to_version(
        self, target_version: int, reason: str = "manual_rollback", expected_active_version: int | None = None
    ) -> FleetWeightVersion:
        """Atomically pin an earlier weight version active and isolate descendant checkpoints."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute(
                    "SELECT * FROM fleet_weight_versions WHERE version = ?", (int(target_version),)
                ).fetchone()
                if target is None:
                    raise VersionNotFoundError(f"target version {target_version} does not exist")
                active_row = self._conn.execute("SELECT version FROM fleet_weight_versions WHERE is_active = 1").fetchone()
                if active_row is None:
                    raise RollbackIsolationError("active version row missing before rollback")
                current_active = int(active_row["version"])
                if expected_active_version is not None and current_active != int(expected_active_version):
                    raise OptimisticLockError(f"rollback expected {expected_active_version}, actual {current_active}")
                now = _utc_now_iso()
                self._conn.execute("UPDATE fleet_weight_versions SET is_active = 0")
                self._conn.execute("UPDATE fleet_weight_versions SET is_active = 1 WHERE version = ?", (int(target_version),))
                self._conn.execute("UPDATE sortie_checkpoints SET status = 'ROLLED_BACK' WHERE weight_version > ?", (int(target_version),))
                self._conn.execute(
                    "INSERT INTO mission_commit_log VALUES (?,?,?,?,?,?,?,?)",
                    (f"rollback:{current_active}->{target_version}:{now}", f"ROLLBACK-{target_version}",
                     current_active, int(target_version), str(target["commit_digest"]), "ROLLED_BACK",
                     json.dumps({"reason": reason}, sort_keys=True), now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_active_version()

    def list_checkpoints(self, limit: int = 50) -> list[SortieCheckpoint]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sortie_checkpoints ORDER BY checkpoint_id DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
            return [
                SortieCheckpoint(
                    int(r["checkpoint_id"]), str(r["mission_query_id"]), int(r["weight_version"]),
                    int(r["active_plot_count"]), str(r["pre_commit_digest"]), str(r["post_commit_digest"]),
                    {k: float(v) for k, v in json.loads(r["feature_means_json"]).items()},
                    {k: float(v) for k, v in json.loads(r["feature_stds_json"]).items()},
                    str(r["status"]), str(r["created_at"]),
                )
                for r in rows
            ]

    def list_commits(self, limit: int = 50) -> list[CommitRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mission_commit_log ORDER BY rowid DESC LIMIT ?", (max(1, int(limit)),)
            ).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def list_vetoed_plots(self, mission_query_id: str | None = None, limit: int = 100) -> list[VetoedPlotRecord]:
        with self._lock:
            if mission_query_id:
                rows = self._conn.execute(
                    "SELECT * FROM vetoed_plots WHERE mission_query_id = ? ORDER BY id DESC LIMIT ?",
                    (mission_query_id, max(1, int(limit))),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM vetoed_plots ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
                ).fetchall()
            return [
                VetoedPlotRecord(
                    str(r["mission_query_id"]), str(r["plot_code"]), str(r["ridge_sector"]),
                    float(r["wind_gust_ms"]), str(r["veto_reason"]), float(r["quarantine_weight"]),
                    str(r["recorded_at"]),
                )
                for r in rows
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

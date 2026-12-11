"""SQLite WAL persistence store for fleet weights, sortie checkpoints, and veto records."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    DEFAULT_FEATURE_WEIGHTS,
    CapacityQuotaError,
    CommitRecord,
    FleetWeightVersion,
    OptimisticLockError,
    RollbackIsolationError,
    ShiftQuotaLedger,
    SortieBookingRecord,
    SortieCheckpoint,
    VersionNotFoundError,
    VetoedPlotRecord,
)

CAPACITY_TICK_SCALE = 1_000_000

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
CREATE TABLE IF NOT EXISTS shift_quota_ledger (
    shift_id TEXT PRIMARY KEY, quota_volume_ticks INTEGER NOT NULL, quota_duration_ticks INTEGER NOT NULL,
    reserved_volume_ticks INTEGER NOT NULL, reserved_duration_ticks INTEGER NOT NULL,
    confirmed_sortie_count INTEGER NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sortie_bookings (
    booking_key TEXT PRIMARY KEY, shift_id TEXT NOT NULL, team_id TEXT NOT NULL,
    sortie_id TEXT NOT NULL, mission_query_id TEXT NOT NULL, plot_codes_json TEXT NOT NULL,
    volume_ticks INTEGER NOT NULL, duration_ticks INTEGER NOT NULL, priority_score REAL NOT NULL,
    weight_version INTEGER NOT NULL, status TEXT NOT NULL, accepted_at TEXT NOT NULL,
    rolled_back_at TEXT
);
"""


def _to_ticks(value: float) -> int:
    return int(round(float(value) * CAPACITY_TICK_SCALE))


def _from_ticks(ticks: int) -> float:
    return round(int(ticks) / CAPACITY_TICK_SCALE, 6)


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

    def _begin_immediate(self) -> None:
        """Open an IMMEDIATE transaction, retrying briefly on cross-connection contention.

        SQLite ``busy_timeout`` does not cover ``BEGIN IMMEDIATE`` lock acquisition in
        every build; two teams confirming against the same WAL file must both make
        progress, so we retry the contended BEGIN rather than surfacing a transient
        "database is locked".
        """
        deadline = time.monotonic() + 5.0
        while True:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                    raise
                time.sleep(0.005)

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
            self._begin_immediate()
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
            self._begin_immediate()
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

    # ------------------------------------------------------------------
    # Shift capacity ledger and atomic sortie booking journal
    # ------------------------------------------------------------------

    def _row_to_ledger(self, r: sqlite3.Row) -> ShiftQuotaLedger:
        return ShiftQuotaLedger(
            shift_id=str(r["shift_id"]),
            quota_volume_l=_from_ticks(r["quota_volume_ticks"]),
            quota_duration_min=_from_ticks(r["quota_duration_ticks"]),
            reserved_volume_l=_from_ticks(r["reserved_volume_ticks"]),
            reserved_duration_min=_from_ticks(r["reserved_duration_ticks"]),
            confirmed_sortie_count=int(r["confirmed_sortie_count"]),
            status=str(r["status"]),
            updated_at=str(r["updated_at"]),
        )

    def _row_to_booking(self, r: sqlite3.Row) -> SortieBookingRecord:
        return SortieBookingRecord(
            booking_key=str(r["booking_key"]), shift_id=str(r["shift_id"]), team_id=str(r["team_id"]),
            sortie_id=str(r["sortie_id"]), mission_query_id=str(r["mission_query_id"]),
            plot_codes=tuple(json.loads(r["plot_codes_json"])),
            volume_l=_from_ticks(r["volume_ticks"]), duration_min=_from_ticks(r["duration_ticks"]),
            priority_score=float(r["priority_score"]), status=str(r["status"]),
            accepted_at=str(r["accepted_at"]),
            rolled_back_at=None if r["rolled_back_at"] is None else str(r["rolled_back_at"]),
        )

    def get_shift_ledger(self, shift_id: str) -> ShiftQuotaLedger | None:
        """Return the persisted aggregate quota ledger for a shift, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shift_quota_ledger WHERE shift_id = ?", (str(shift_id),)
            ).fetchone()
            return None if row is None else self._row_to_ledger(row)

    def ensure_shift_ledger(
        self, shift_id: str, quota_volume_l: float, quota_duration_min: float
    ) -> ShiftQuotaLedger:
        """Create the shift ledger on first use; existing quota is never silently inflated."""
        if not shift_id or not shift_id.strip():
            raise ValueError("shift_id must be non-empty")
        with self._lock:
            self._begin_immediate()
            try:
                row = self._conn.execute(
                    "SELECT * FROM shift_quota_ledger WHERE shift_id = ?", (str(shift_id),)
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        "INSERT INTO shift_quota_ledger VALUES (?,?,?,?,?,?,?,?)",
                        (str(shift_id), _to_ticks(quota_volume_l), _to_ticks(quota_duration_min),
                         0, 0, 0, "OPEN", _utc_now_iso()),
                    )
                elif (_from_ticks(row["quota_volume_ticks"]) < quota_volume_l - 1e-9
                      or _from_ticks(row["quota_duration_ticks"]) < quota_duration_min - 1e-9):
                    # A later team may only widen, never shrink, the shared quota.
                    self._conn.execute(
                        "UPDATE shift_quota_ledger SET quota_volume_ticks = ?, quota_duration_ticks = ?, "
                        "updated_at = ? WHERE shift_id = ?",
                        (max(int(row["quota_volume_ticks"]), _to_ticks(quota_volume_l)),
                         max(int(row["quota_duration_ticks"]), _to_ticks(quota_duration_min)),
                         _utc_now_iso(), str(shift_id)),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_shift_ledger(shift_id)  # type: ignore[return-value]

    def confirm_sortie_bookings(
        self,
        *,
        shift_id: str,
        team_id: str,
        bookings: Sequence[dict[str, Any]],
        quota_volume_l: float,
        quota_duration_min: float,
        weight_version: int,
        allow_partial: bool = True,
        commit_digest: str = "",
    ) -> tuple[list[SortieBookingRecord], list[dict[str, Any]], ShiftQuotaLedger]:
        """Atomically admit sortie reservations so the shared shift quota is never exceeded.

        Bookings are evaluated in deterministic ``(-priority, sortie_id, booking_key)``
        order under a single ``BEGIN IMMEDIATE`` transaction. Replays of an existing
        ``booking_key`` return the original decision without double-counting capacity.
        With ``allow_partial=False`` any overrun declines the whole batch and raises
        :class:`CapacityQuotaError` without mutating the ledger.
        """
        with self._lock:
            self._begin_immediate()
            try:
                row = self._conn.execute(
                    "SELECT * FROM shift_quota_ledger WHERE shift_id = ?", (str(shift_id),)
                ).fetchone()
                now = _utc_now_iso()
                if row is None:
                    self._conn.execute(
                        "INSERT INTO shift_quota_ledger VALUES (?,?,?,?,?,?,?,?)",
                        (str(shift_id), _to_ticks(quota_volume_l), _to_ticks(quota_duration_min),
                         0, 0, 0, "OPEN", now),
                    )
                    row = self._conn.execute(
                        "SELECT * FROM shift_quota_ledger WHERE shift_id = ?", (str(shift_id),)
                    ).fetchone()
                quota_v = max(int(row["quota_volume_ticks"]), _to_ticks(quota_volume_l))
                quota_d = max(int(row["quota_duration_ticks"]), _to_ticks(quota_duration_min))
                reserved_v = int(row["reserved_volume_ticks"])
                reserved_d = int(row["reserved_duration_ticks"])
                count = int(row["confirmed_sortie_count"])

                ordered = sorted(
                    bookings,
                    key=lambda b: (
                        -float(b.get("priority_score", 0.0)),
                        str(b.get("sortie_id", "")),
                        str(b.get("booking_key", "")),
                    ),
                )
                accepted: list[SortieBookingRecord] = []
                declined: list[dict[str, Any]] = []
                new_rows: list[tuple[Any, ...]] = []
                pending = {"v": reserved_v, "d": reserved_d, "n": count}

                for item in ordered:
                    key = str(item["booking_key"])
                    vol_t, dur_t = _to_ticks(item["volume_l"]), _to_ticks(item["duration_min"])
                    existing = self._conn.execute(
                        "SELECT * FROM sortie_bookings WHERE booking_key = ?", (key,)
                    ).fetchone()
                    if existing is not None:
                        rec = self._row_to_booking(existing)
                        if rec.status == "ACTIVE":
                            accepted.append(rec)
                        else:
                            declined.append({
                                "booking_key": key, "sortie_id": rec.sortie_id,
                                "reason": "booking_cancelled", "plot_codes": list(rec.plot_codes),
                                "volume_l": rec.volume_l, "duration_min": rec.duration_min,
                            })
                        continue

                    fit = pending["v"] + vol_t <= quota_v and pending["d"] + dur_t <= quota_d
                    if fit:
                        pending["v"] += vol_t
                        pending["d"] += dur_t
                        pending["n"] += 1
                        rec = SortieBookingRecord(
                            key, str(shift_id), str(team_id), str(item.get("sortie_id", "")),
                            str(item.get("mission_query_id", "")),
                            tuple(str(c) for c in item.get("plot_codes", ())),
                            _from_ticks(vol_t), _from_ticks(dur_t),
                            float(item.get("priority_score", 0.0)), "ACTIVE", now, None,
                        )
                        accepted.append(rec)
                        new_rows.append((
                            key, rec.shift_id, rec.team_id, rec.sortie_id, rec.mission_query_id,
                            json.dumps(list(rec.plot_codes)), vol_t, dur_t, rec.priority_score,
                            int(weight_version), "ACTIVE", now, None,
                        ))
                    else:
                        reason = ("shift_volume_quota_exceeded"
                                  if pending["v"] + vol_t > quota_v
                                  else "shift_duration_quota_exceeded")
                        declined.append({
                            "booking_key": key, "sortie_id": str(item.get("sortie_id", "")),
                            "reason": reason,
                            "plot_codes": [str(c) for c in item.get("plot_codes", ())],
                            "volume_l": _from_ticks(vol_t), "duration_min": _from_ticks(dur_t),
                        })

                if declined and not allow_partial:
                    # All-or-nothing: decline the whole batch, leave the ledger untouched.
                    raise CapacityQuotaError(
                        f"shift {shift_id} quota exceeded; {len(declined)} sorties declined",
                        shift_id=str(shift_id),
                        declined_sorties=tuple(d["sortie_id"] for d in declined),
                    )

                if new_rows:
                    self._conn.executemany(
                        "INSERT INTO sortie_bookings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", new_rows
                    )
                    self._conn.execute(
                        "UPDATE shift_quota_ledger SET reserved_volume_ticks = ?, reserved_duration_ticks = ?, "
                        "confirmed_sortie_count = ?, quota_volume_ticks = ?, quota_duration_ticks = ?, "
                        "updated_at = ? WHERE shift_id = ?",
                        (pending["v"], pending["d"], pending["n"], quota_v, quota_d, now, str(shift_id)),
                    )
                elif quota_v != int(row["quota_volume_ticks"]) or quota_d != int(row["quota_duration_ticks"]):
                    self._conn.execute(
                        "UPDATE shift_quota_ledger SET quota_volume_ticks = ?, quota_duration_ticks = ?, "
                        "updated_at = ? WHERE shift_id = ?",
                        (quota_v, quota_d, now, str(shift_id)),
                    )
                self._conn.execute("COMMIT")
            except CapacityQuotaError:
                self._conn.execute("ROLLBACK")
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            ledger = self.get_shift_ledger(shift_id)
            assert ledger is not None
            return accepted, declined, ledger

    def list_sortie_bookings(
        self, shift_id: str | None = None, status: str | None = None, limit: int = 200
    ) -> list[SortieBookingRecord]:
        """Journal lookup used by reconciliation; rolled-back weights never void active bookings."""
        with self._lock:
            clauses: list[str] = []
            params: list[Any] = []
            if shift_id is not None:
                clauses.append("shift_id = ?")
                params.append(str(shift_id))
            if status is not None:
                clauses.append("status = ?")
                params.append(str(status))
            where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(max(1, int(limit)))
            rows = self._conn.execute(
                f"SELECT * FROM sortie_bookings{where} ORDER BY accepted_at, booking_key LIMIT ?", params
            ).fetchall()
            return [self._row_to_booking(r) for r in rows]

    def cancel_sortie_booking(self, booking_key: str, reason: str = "manual_release") -> ShiftQuotaLedger | None:
        """Compensating release: void one active booking and return its capacity to the shift."""
        with self._lock:
            self._begin_immediate()
            try:
                row = self._conn.execute(
                    "SELECT * FROM sortie_bookings WHERE booking_key = ?", (str(booking_key),)
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None
                if str(row["status"]) != "ACTIVE":
                    self._conn.execute("COMMIT")
                    return self.get_shift_ledger(str(row["shift_id"]))
                shift_id = str(row["shift_id"])
                now = _utc_now_iso()
                self._conn.execute(
                    "UPDATE sortie_bookings SET status = 'CANCELLED', rolled_back_at = ? WHERE booking_key = ?",
                    (now, str(booking_key)),
                )
                self._conn.execute(
                    "UPDATE shift_quota_ledger SET reserved_volume_ticks = MAX(0, reserved_volume_ticks - ?), "
                    "reserved_duration_ticks = MAX(0, reserved_duration_ticks - ?), "
                    "confirmed_sortie_count = MAX(0, confirmed_sortie_count - 1), updated_at = ? WHERE shift_id = ?",
                    (int(row["volume_ticks"]), int(row["duration_ticks"]), now, shift_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_shift_ledger(shift_id)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

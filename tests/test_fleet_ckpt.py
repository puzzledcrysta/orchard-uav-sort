"""Unit tests for fleet_ckpt: SQLite WAL persistence, optimistic locking, idempotency, and rollback."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from orchard_uav_sort.fleet_ckpt import (
    DEFAULT_FEATURE_WEIGHTS,
    FleetCheckpointStore,
    OptimisticLockError,
    VersionNotFoundError,
)
from orchard_uav_sort.plot_intake import FEATURE_NAMES


class TestFleetCheckpointStore(unittest.TestCase):
    def _commit_kwargs(self, key: str, expected_version: int, **overrides: object) -> dict[str, object]:
        base: dict[str, object] = {
            "idempotency_key": key,
            "mission_query_id": "M-CKPT",
            "expected_version": expected_version,
            "new_weights": dict(DEFAULT_FEATURE_WEIGHTS),
            "new_bias": 0.52,
            "new_step_index": 1,
            "learning_rate": 0.05,
            "active_plot_count": 10,
            "pre_commit_digest": f"dig-{key}",
            "post_commit_digest": f"dig-{key}",
            "feature_means": {f: 0.5 for f in FEATURE_NAMES},
            "feature_stds": {f: 1.0 for f in FEATURE_NAMES},
        }
        base.update(overrides)
        return base

    def test_bootstrap_initializes_wal_schema_and_version_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "orchard.sqlite3"
            store = FleetCheckpointStore(db_path)
            try:
                active = store.get_active_version()
                self.assertEqual(active.version, 1)
                self.assertEqual(active.weights, DEFAULT_FEATURE_WEIGHTS)
                conn = sqlite3.connect(db_path)
                try:
                    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                finally:
                    conn.close()
                self.assertEqual(str(mode).lower(), "wal")
                for tbl in ("fleet_weight_versions", "sortie_checkpoints", "mission_commit_log", "vetoed_plots"):
                    self.assertIn(tbl, tables)
            finally:
                store.close()

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            w2 = {**DEFAULT_FEATURE_WEIGHTS, "pest_pressure_idx": 0.61}
            ver2, _, replayed = store.commit_version_update(**self._commit_kwargs("k-v2", 1, new_weights=w2))
            self.assertEqual(ver2.version, 2)
            self.assertFalse(replayed)
            with self.assertRaises(OptimisticLockError):
                store.commit_version_update(**self._commit_kwargs("k-stale", 1, new_weights=w2))
            self.assertEqual(store.get_active_version().version, 2)
        finally:
            store.close()

    def test_idempotent_commit_replay_returns_existing_version_without_double_step(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            w2 = {**DEFAULT_FEATURE_WEIGHTS, "canopy_density_idx": 0.41}
            v1, c1, r1 = store.commit_version_update(**self._commit_kwargs("idem-k", 1, new_weights=w2))
            v2, c2, r2 = store.commit_version_update(**self._commit_kwargs("idem-k", 1, new_weights=w2, new_step_index=99))
            self.assertFalse(r1)
            self.assertTrue(r2)
            self.assertEqual(v2.version, v1.version)
            self.assertEqual(v2.step_index, 1)
            self.assertEqual(c2.idempotency_key, c1.idempotency_key)
            self.assertEqual(len(store.list_versions()), 2)
        finally:
            store.close()

    def test_rollback_restores_target_version_and_marks_descendant_checkpoints_rolled_back(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            w2 = {**DEFAULT_FEATURE_WEIGHTS, "slope_deg": -0.25}
            store.commit_version_update(**self._commit_kwargs("k-2", 1, new_weights=w2))
            restored = store.rollback_to_version(1, reason="drift_hold", expected_active_version=2)
            self.assertEqual(restored.version, 1)
            self.assertEqual(restored.weights, DEFAULT_FEATURE_WEIGHTS)
            cps = store.list_checkpoints()
            self.assertEqual(len(cps), 1)
            self.assertEqual(cps[0].status, "ROLLED_BACK")
        finally:
            store.close()

    def test_rollback_missing_version_raises_version_not_found(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            with self.assertRaises(VersionNotFoundError):
                store.rollback_to_version(999, reason="invalid")
        finally:
            store.close()

    def test_vetoed_plots_persisted_and_filterable_by_mission(self) -> None:
        store = FleetCheckpointStore(":memory:")
        try:
            store.commit_version_update(
                **self._commit_kwargs(
                    "k-veto-1", 1, mission_query_id="M-WIND-A",
                    vetoed_plots=[{
                        "mission_query_id": "M-WIND-A", "plot_code": "NR-09",
                        "ridge_sector": "north_ridge", "wind_gust_ms": 9.8,
                        "veto_reason": "gust_exceeds_safety_ceiling", "quarantine_weight": 0.0,
                    }],
                )
            )
            vetoes = store.list_vetoed_plots(mission_query_id="M-WIND-A")
            self.assertEqual(len(vetoes), 1)
            self.assertEqual(vetoes[0].plot_code, "NR-09")
            self.assertEqual(store.list_vetoed_plots(mission_query_id="M-OTHER"), [])
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()

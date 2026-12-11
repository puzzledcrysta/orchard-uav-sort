"""Unit tests for uav_replay: 5-mode parity fuzzer, rollback dirty-state replay, and memory benchmark."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from orchard_uav_sort.sortie_rank import EXECUTION_MODES
from orchard_uav_sort.uav_replay import UavReplayService


class TestUavReplayService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = UavReplayService()

    def test_five_mode_parity_fuzzer_passes_multiple_rounds(self) -> None:
        report = self.svc.run_five_mode_parity_fuzzer(
            rounds=2, items_per_round=12, base_seed=202611
        )
        self.assertTrue(report.all_passed, msg=f"mismatches: {report.mismatches}")
        self.assertEqual(report.modes_checked, EXECUTION_MODES)
        self.assertEqual(len(report.sample_snapshots), len(EXECUTION_MODES))
        digests = {s.ranking_digest for s in report.sample_snapshots}
        self.assertEqual(len(digests), 1)

    def test_five_mode_parity_fuzzer_holds_under_large_ferry_distance_offset(self) -> None:
        report = self.svc.run_five_mode_parity_fuzzer(
            rounds=1,
            items_per_round=12,
            base_seed=9191,
            shift_offset=1_000_000_000.0,
            inject_dropout=True,
        )
        self.assertTrue(report.all_passed, msg=f"mismatches: {report.mismatches}")
        self.assertEqual(len(report.mismatches), 0)

    def test_rollback_dirty_state_replay_verifies_isolation_and_stale_lock(self) -> None:
        report = self.svc.run_rollback_dirty_state_replay(":memory:")
        self.assertTrue(report.passed, msg=f"details: {report.details}")
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.dirty_checkpoint_isolated)
        self.assertTrue(report.stale_write_blocked)
        self.assertEqual(report.initial_version, 1)
        self.assertEqual(report.rolled_back_to_version, 1)
        self.assertGreater(report.post_rollback_commit_version, report.committed_version)

    def test_rollback_dirty_state_replay_works_on_disk_wal_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "replay_wal.sqlite3")
            report = self.svc.run_rollback_dirty_state_replay(db_file)
            self.assertTrue(report.passed)
            self.assertTrue(Path(db_file).exists())

    def test_memory_benchmark_stays_linear_and_bounded(self) -> None:
        bench = self.svc.run_memory_benchmark(items=240, batches=12, seed=202611)
        self.assertEqual(bench.items, 240)
        self.assertEqual(bench.batches, 12)
        self.assertTrue(bench.memory_bounded_ok)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)

    def test_replay_reports_serialize_cleanly_to_dicts(self) -> None:
        fuzz_d = self.svc.run_five_mode_parity_fuzzer(rounds=1, items_per_round=10).to_dict()
        rb_d = self.svc.run_rollback_dirty_state_replay().to_dict()
        mem_d = self.svc.run_memory_benchmark(items=80, batches=4).to_dict()
        self.assertIn("all_passed", fuzz_d)
        self.assertIn("stale_write_blocked", rb_d)
        self.assertIn("peak_memory_kb", mem_d)


if __name__ == "__main__":
    unittest.main()

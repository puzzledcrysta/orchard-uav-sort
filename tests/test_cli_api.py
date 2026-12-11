"""Unit tests for CLI commands and pure-stdlib HTTP API endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from orchard_uav_sort.cli import main as cli_main
from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore
from orchard_uav_sort.http_api import OrchardHttpApplication, create_server
from orchard_uav_sort.plot_intake import build_synthetic_orchard_mission


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.store = FleetCheckpointStore(":memory:")
        self.app = OrchardHttpApplication(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_healthz_and_routes_direct_dispatch(self) -> None:
        code_h, health = self.app.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_version"], 1)

        code_r, routes = self.app.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertEqual(
            paths,
            {
                "/healthz",
                "/routes",
                "/api/orchard/sort",
                "/api/orchard/schedule",
                "/api/orchard/shift",
                "/api/orchard/versions",
                "/api/orchard/rollback",
                "/api/orchard/audit",
            },
        )

    def test_sort_commit_versions_audit_and_rollback_http_flow(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("API-M-01", count=12, seed=61, cutoff_ts=cutoff)
        payload = {
            "candidates": [p.to_dict() for p in mission],
            "cutoff_ts": cutoff,
            "micro_batch_size": 3,
            "top_k": 4,
            "execution_mode": "ridge_sharded",
            "commit": True,
            "idempotency_key": "api-flow-k1",
            "expected_version": 1,
            "max_cross_ridge_score_spread": 5.0,
            "max_cross_ridge_residual_spread": 5.0,
            "max_veto_ratio": 0.80,
        }
        code_s, sort_res = self.app.dispatch(
            "POST", "/api/orchard/sort", json.dumps(payload).encode("utf-8")
        )
        self.assertEqual(code_s, 200)
        self.assertEqual(sort_res["audit"]["mission_status"], "APPROVED")
        self.assertEqual(sort_res["audit"]["committed_version"], 2)

        code_v, ver_res = self.app.dispatch("GET", "/api/orchard/versions?limit=5")
        self.assertEqual(code_v, 200)
        self.assertEqual(ver_res["active_version"]["version"], 2)

        code_a, aud_res = self.app.dispatch("GET", "/api/orchard/audit?mission_query_id=API-M-01")
        self.assertEqual(code_a, 200)
        self.assertGreaterEqual(len(aud_res["commits"]), 1)

        code_rb, rb_res = self.app.dispatch(
            "POST",
            "/api/orchard/rollback",
            json.dumps({"target_version": 1, "expected_active_version": 2}).encode("utf-8"),
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb_res["active_version"]["version"], 1)

    def test_sort_conflict_and_validation_errors_return_expected_http_codes(self) -> None:
        code_bad, bad = self.app.dispatch(
            "POST", "/api/orchard/sort", json.dumps({"candidates": []}).encode("utf-8")
        )
        self.assertEqual(code_bad, 400)
        self.assertIn("error", bad)

        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("API-CONF", count=8, seed=12, cutoff_ts=cutoff)
        stale_payload = {
            "candidates": [p.to_dict() for p in mission],
            "cutoff_ts": cutoff,
            "commit": True,
            "idempotency_key": "api-stale-k1",
            "expected_version": 99,
            "max_cross_ridge_score_spread": 5.0,
            "max_cross_ridge_residual_spread": 5.0,
        }
        code_conf, conf = self.app.dispatch(
            "POST", "/api/orchard/sort", json.dumps(stale_payload).encode("utf-8")
        )
        self.assertEqual(code_conf, 409)
        self.assertEqual(conf["code"], "optimistic_lock_conflict")

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, app = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["active_version"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            app.store.close()

    def test_cli_demo_and_fault_replay_exit_zero_with_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_data["micro_vs_ridge_exact_parity"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc_fault = cli_main(["fault-replay"])
        self.assertEqual(rc_fault, 0)
        fault_data = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_data["all_passed"])

    def test_cli_bench_runs_with_custom_items_and_batches(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["benchmark"]["items"], 120)
        self.assertEqual(data["benchmark"]["batches"], 6)
        self.assertTrue(data["benchmark"]["memory_bounded_ok"])

    def test_schedule_endpoint_plans_and_confirms_under_shared_quota(self) -> None:
        cutoff = 1765200000
        mission = build_synthetic_orchard_mission("API-SCHED", count=14, seed=71, cutoff_ts=cutoff)
        base_payload = {
            "candidates": [p.to_dict() for p in mission],
            "cutoff_ts": cutoff,
            "micro_batch_size": 3,
            "shift_id": "API-SHIFT",
            "capacity": {"tank_capacity_l": 20.0, "max_sorties_per_shift": 12},
        }
        code_plan, plan_res = self.app.dispatch(
            "POST", "/api/orchard/schedule", json.dumps(base_payload).encode("utf-8")
        )
        self.assertEqual(code_plan, 200)
        schedule = plan_res["schedule"]
        self.assertGreater(schedule["sortie_count"], 0)
        for sortie in schedule["sorties"]:
            self.assertLessEqual(sortie["total_volume_l"], 20.0 + 1e-9)
            self.assertLessEqual(sortie["total_duration_min"], 25.0 + 1e-9)

        confirm_payload = {**base_payload, "confirm": True, "team_id": "TEAM-A"}
        code_c, conf_res = self.app.dispatch(
            "POST", "/api/orchard/schedule", json.dumps(confirm_payload).encode("utf-8")
        )
        self.assertEqual(code_c, 200)
        confirmation = conf_res["confirmation"]
        self.assertLessEqual(
            confirmation["consumed_volume_l"], confirmation["volume_quota_l"] + 1e-6
        )

        code_s, shift_res = self.app.dispatch("GET", "/api/orchard/shift?shift_id=API-SHIFT")
        self.assertEqual(code_s, 200)
        self.assertEqual(shift_res["ledger"]["shift_id"], "API-SHIFT")
        self.assertEqual(
            len(shift_res["active_bookings"]), confirmation["accepted_sortie_count"]
        )

    def test_schedule_endpoint_rejects_empty_candidates(self) -> None:
        code, body = self.app.dispatch(
            "POST", "/api/orchard/schedule", json.dumps({"candidates": []}).encode("utf-8")
        )
        self.assertEqual(code, 400)
        self.assertIn("error", body)

    def test_cli_schedule_and_schedule_bench_exit_zero(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["schedule", "--items", "30", "--batches", "4"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["batch_invariance"]["all_passed"])
        self.assertGreater(data["schedule"]["sortie_count"], 0)

        buf_b = io.StringIO()
        with redirect_stdout(buf_b):
            rc_b = cli_main(["schedule-bench", "--items", "120", "--batches", "6"])
        self.assertEqual(rc_b, 0)
        bench = json.loads(buf_b.getvalue())["benchmark"]
        self.assertTrue(bench["within_two_x"])


if __name__ == "__main__":
    unittest.main()

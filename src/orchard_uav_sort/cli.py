"""Command-line interface for orchard_uav_sort (demo, bench, fault-replay, serve)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from orchard_uav_sort.fleet_ckpt import FleetCheckpointStore
from orchard_uav_sort.http_api import create_server
from orchard_uav_sort.plot_intake import IntakeWindow, build_synthetic_orchard_mission
from orchard_uav_sort.sortie_rank import RankPolicy, SortieRankService
from orchard_uav_sort.sortie_schedule import SortieCapacityPolicy, SortieScheduleService
from orchard_uav_sort.uav_replay import UavReplayService
from orchard_uav_sort.zone_audit import AuditThresholds, ZoneAuditService


def _demo_deadline_candidates(cutoff_ts: int) -> list:
    """Synthetic far-slope plots whose control window closes at different times.

    Mixes three cases so the demo exercises deadline adjudication:
    * a severe far-slope plot whose window already closed after a late report
      (unrecoverable — must be flagged ``deadline_at_risk``);
    * severe far-slope plots that can no longer wait for the next shift, so they
      are packed ahead of background work in the current shift;
    * background plots that can safely defer to the next shift.
    """
    from dataclasses import replace

    base = build_synthetic_orchard_mission(
        mission_query_id="DEMO-ORCHARD-2026", count=16, seed=202611, cutoff_ts=cutoff_ts
    )
    far_slope = []
    for idx, plot in enumerate(base):
        if plot.is_buffer_pad:
            far_slope.append(plot)
            continue
        if idx == 0:
            # Late report: the control window for this far-slope hotspot already shut.
            far_slope.append(replace(plot, deadline_ts=cutoff_ts - 60, pest_pressure_idx=0.97))
        elif idx % 5 == 1:
            # Severe far-slope plot: closes before the next shift can serve it.
            far_slope.append(replace(plot, deadline_ts=cutoff_ts + 600, pest_pressure_idx=0.95))
        elif idx % 5 == 2:
            far_slope.append(replace(plot, deadline_ts=cutoff_ts + 7200))
        else:
            far_slope.append(plot)
    return far_slope


def run_demo_command() -> dict[str, object]:
    """Execute a complete orchard sortie ranking, 5-mode parity check, and audited commit."""
    store = FleetCheckpointStore(":memory:")
    try:
        cutoff_ts = 1765200000
        mission = build_synthetic_orchard_mission(
            mission_query_id="DEMO-ORCHARD-2026",
            count=16,
            seed=202611,
            include_pads=True,
            include_future=True,
            cutoff_ts=cutoff_ts,
        )
        rank_svc = SortieRankService()
        audit_svc = ZoneAuditService()
        schedule_svc = SortieScheduleService()
        win = IntakeWindow(cutoff_ts=cutoff_ts, micro_batch_size=4)
        rpol = RankPolicy(top_k=5, max_grad_norm=1.0)

        micro_res = rank_svc.execute_mission_ranking(
            mission, store, window=win, rank_policy=rpol, execution_mode="micro_batch"
        )
        sharded_res = rank_svc.execute_mission_ranking(
            mission, store, window=win, rank_policy=rpol, execution_mode="ridge_sharded"
        )
        verdict = audit_svc.audit_and_commit_mission(
            micro_res,
            store,
            idempotency_key="demo-commit-001",
            expected_version=micro_res.base_weight_version,
            thresholds=AuditThresholds(
                max_cross_ridge_score_spread=5.0,
                max_cross_ridge_residual_spread=5.0,
                max_veto_ratio=0.70,
            ),
        )

        deadline_mission = _demo_deadline_candidates(cutoff_ts)
        deadline_res = rank_svc.execute_mission_ranking(
            deadline_mission, store, window=win, rank_policy=RankPolicy(top_k=len(mission)),
            execution_mode="micro_batch",
        )
        plan = schedule_svc.plan_schedule(
            deadline_res.ranked_zones, deadline_mission, SortieCapacityPolicy(),
            shift_id="DEMO-SHIFT-1", now_ts=cutoff_ts,
        )
        confirmation = schedule_svc.confirm_shift_plan(
            plan, store, team_id="DEMO-TEAM-A", weight_version=deadline_res.base_weight_version,
        )
        return {
            "command": "demo",
            "mission_query_id": micro_res.mission_query_id,
            "micro_vs_ridge_exact_parity": (
                micro_res.ranking_digest == sharded_res.ranking_digest
                and micro_res.reduction.reduction_digest == sharded_res.reduction.reduction_digest
            ),
            "intake_counts": micro_res.intake_counts,
            "flight_clearance": micro_res.drift_report.fleet_flight_clearance,
            "vetoed_plot_codes": list(micro_res.vetoed_plot_codes),
            "top_k_zones": [z.to_dict() for z in micro_res.top_k_zones],
            "audit_verdict": verdict.to_dict(),
            "schedule": plan.to_dict(),
            "confirmation": confirmation.to_dict(),
        }
    finally:
        store.close()


def run_bench_command(items: int, batches: int) -> dict[str, object]:
    """Run tracemalloc bounded-memory streaming micro-batch benchmark."""
    replay = UavReplayService()
    report = replay.run_memory_benchmark(items=items, batches=batches)
    return {
        "command": "bench",
        "benchmark": report.to_dict(),
    }


def run_fault_replay_command() -> dict[str, object]:
    """Run 5-mode parity fuzzer (including +1e9 shift offset) and rollback dirty-state replay."""
    replay = UavReplayService()
    fuzz_standard = replay.run_five_mode_parity_fuzzer(
        rounds=2, items_per_round=14, base_seed=202611, shift_offset=0.0
    )
    fuzz_shifted = replay.run_five_mode_parity_fuzzer(
        rounds=1, items_per_round=12, base_seed=202699, shift_offset=1_000_000_000.0
    )
    rollback_rep = replay.run_rollback_dirty_state_replay()
    all_ok = fuzz_standard.all_passed and fuzz_shifted.all_passed and rollback_rep.passed
    return {
        "command": "fault-replay",
        "all_passed": all_ok,
        "five_mode_parity": fuzz_standard.to_dict(),
        "shifted_offset_parity": fuzz_shifted.to_dict(),
        "rollback_dirty_state_replay": rollback_rep.to_dict(),
    }


def run_schedule_command(items: int, batches: int) -> dict[str, object]:
    """Run capacity-constrained planning, batch-invariance check, and confirmation."""
    cutoff_ts = 1765200000
    mission = build_synthetic_orchard_mission(
        "CLI-SCHEDULE", count=items, seed=202611, cutoff_ts=cutoff_ts
    )
    store = FleetCheckpointStore(":memory:")
    try:
        rank_svc = SortieRankService()
        schedule_svc = SortieScheduleService()
        policy = SortieCapacityPolicy()
        result = rank_svc.execute_mission_ranking(
            mission, store, window=IntakeWindow(cutoff_ts=cutoff_ts, micro_batch_size=4),
            rank_policy=RankPolicy(top_k=len(mission)), execution_mode="micro_batch",
        )
        plan = schedule_svc.plan_schedule(
            result.ranked_zones, mission, policy, shift_id="CLI-SHIFT-1", now_ts=cutoff_ts
        )
        parity = schedule_svc.verify_batch_invariance(
            mission, policy, store, rounds=3,
            batch_size=max(1, (items + max(1, batches) - 1) // max(1, batches)),
            shift_id="CLI-SHIFT-1", now_ts=cutoff_ts,
        )
        confirmation = schedule_svc.confirm_shift_plan(
            plan, store, team_id="CLI-TEAM-A", weight_version=result.base_weight_version
        )
        return {
            "command": "schedule",
            "schedule": plan.to_dict(),
            "confirmation": confirmation.to_dict(),
            "batch_invariance": parity.to_dict(),
            "all_passed": parity.all_passed,
        }
    finally:
        store.close()


def run_schedule_bench_command(items: int, batches: int) -> dict[str, object]:
    """Benchmark scheduling overhead against the pure ranking baseline (limit: 2x)."""
    report = SortieScheduleService().run_schedule_benchmark(items=items, batches=batches)
    return {"command": "schedule-bench", "benchmark": report.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orchard_uav_sort",
        description="Hillside orchard UAV spraying zone ranking & micro-batch parity engine",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("demo", help="Run end-to-end orchard ranking, parity check, and audited commit")

    bench_p = sub.add_parser("bench", help="Run linear-memory micro-batch benchmark")
    bench_p.add_argument("--items", type=int, default=600, help="Number of orchard plots")
    bench_p.add_argument("--batches", type=int, default=30, help="Number of micro-batches")

    sub.add_parser(
        "fault-replay",
        help="Run 5-mode parity fuzzer and concurrent version-rollback dirty-state replay",
    )

    sched_p = sub.add_parser("schedule", help="Plan capacity-constrained sorties and verify batch invariance")
    sched_p.add_argument("--items", type=int, default=60, help="Number of orchard plots")
    sched_p.add_argument("--batches", type=int, default=6, help="Number of micro-batches")

    sched_bench_p = sub.add_parser("schedule-bench", help="Benchmark scheduling overhead (limit 2x baseline)")
    sched_bench_p.add_argument("--items", type=int, default=600, help="Number of orchard plots")
    sched_bench_p.add_argument("--batches", type=int, default=30, help="Number of micro-batches")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API")
    serve_p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=18494, help="Bind TCP port")
    serve_p.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Optional SQLite WAL database file path (defaults to env or :memory:)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        payload = run_demo_command()
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["micro_vs_ridge_exact_parity"] else 1

    if args.subcommand == "bench":
        payload = run_bench_command(items=args.items, batches=args.batches)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        bench_info = payload["benchmark"]
        return 0 if isinstance(bench_info, dict) and bench_info.get("memory_bounded_ok") else 1

    if args.subcommand == "fault-replay":
        payload = run_fault_replay_command()
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["all_passed"] else 1

    if args.subcommand == "schedule":
        payload = run_schedule_command(items=args.items, batches=args.batches)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["all_passed"] else 1

    if args.subcommand == "schedule-bench":
        payload = run_schedule_bench_command(items=args.items, batches=args.batches)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["benchmark"]["within_two_x"] else 1

    if args.subcommand == "serve":
        server, app = create_server(host=args.host, port=args.port, db_path=args.db_path)
        bound_host, bound_port = server.server_address[:2]
        print(
            json.dumps(
                {
                    "status": "listening",
                    "host": bound_host,
                    "port": bound_port,
                    "active_version": app.store.get_active_version().version,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.store.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())

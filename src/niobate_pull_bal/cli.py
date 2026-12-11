"""Command-line entry point for demo, scaling benchmark, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from niobate_pull_bal.facet_verify.service import run_scaling_benchmark
from niobate_pull_bal.http_api import create_server
from niobate_pull_bal.pipeline import NiobatePullPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="niobate_pull_bal",
        description="Lithium niobate Czochralski crystal pulling micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run an end-to-end growth batch demo with five-state audit")
    demo_cmd.add_argument("--boules", type=int, default=48, help="Synthetic furnace frames to process")
    demo_cmd.add_argument("--chunk", type=int, default=12, help="Micro-batch slice size")

    bench_cmd = sub.add_parser("bench", help="Measure O(N) throughput, P95 latency, and peak memory")
    bench_cmd.add_argument("--boules", type=int, default=600, help="Number of boule frames to benchmark")
    bench_cmd.add_argument("--chunk", type=int, default=48, help="Micro-batch slice size")
    bench_cmd.add_argument("--seed", type=int, default=1403, help="Deterministic RNG seed")

    sub.add_parser(
        "fault-replay",
        help="Replay meniscus oscillation veto, shoulder preservation, idempotency, and shard retraction",
    )

    sub.add_parser(
        "baseline-replay",
        help="Replay thermal baseline adjudication: split/whole equivalence, anomaly hold, aging adoption, rollback",
    )

    serve_cmd = sub.add_parser("serve", help="Start the standard-library HTTP API server")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve_cmd.add_argument("--db", default=":memory:", help="SQLite WAL journal database path")

    return parser


def execute_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            payload = pipe.run_demo(boules=args.boules, chunk_size=args.chunk)
            summary = {
                "command": "demo",
                "recipe_version": payload["recipe_version"],
                "accepted_frames": payload["accepted_frames"],
                "padded_dropped": payload["padded_dropped"],
                "occ_version": payload["occ_version"],
                "reduction_digest": payload["reduction_digest"],
                "veto_summary": payload["veto_summary"],
                "all_equivalent": payload["reconciliation"]["all_equivalent"],
                "max_weight_diff": payload["reconciliation"]["max_weight_diff"],
                "pre_convexity_rmse": payload["step_report"]["pre_convexity_rmse"],
                "post_convexity_rmse": payload["step_report"]["post_convexity_rmse"],
            }
            return 0, summary
        finally:
            pipe.close()

    if args.command == "bench":
        report = run_scaling_benchmark(boules=args.boules, chunk_size=args.chunk, seed=args.seed)
        payload = report.to_dict()
        payload["command"] = "bench"
        return 0, payload

    if args.command == "fault-replay":
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            payload = pipe.run_fault_replay()
            payload["command"] = "fault-replay"
            return 0, payload
        finally:
            pipe.close()

    if args.command == "baseline-replay":
        pipe = NiobatePullPipeline(db_path=":memory:")
        try:
            payload = pipe.run_baseline_replay()
            payload["command"] = "baseline-replay"
            return 0, payload
        finally:
            pipe.close()

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {"event": "server_started", "host": args.host, "port": args.port, "db": args.db},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0, None

    return 2, {"error": "unknown_command"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = execute_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())

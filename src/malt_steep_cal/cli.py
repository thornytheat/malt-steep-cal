"""Command-line entry point for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import create_server
from .pipeline import MaltingCalibrationPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="malt_steep_cal",
        description="Germination box malting extract-yield micro-batch calibration CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run five-mode equivalence and batch alignment demonstration.")

    bench_p = sub.add_parser("bench", help="Run O(N) streaming throughput and memory benchmark.")
    bench_p.add_argument("--boxes", type=int, default=600, help="Number of synthetic boxes to process.")
    bench_p.add_argument("--chunk-size", type=int, default=6, help="Micro-batch chunk size.")
    bench_p.add_argument("--seed", type=int, default=1406, help="Deterministic PRNG seed.")

    sub.add_parser("fault-replay", help="Replay edge faults, extreme scales, and shard rollback.")

    serve_p = sub.add_parser("serve", help="Start HTTP API calibration service.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port.")
    serve_p.add_argument("--db", default=":memory:", help="SQLite WAL ledger path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipeline = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            output = pipeline.run_demo()
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0 if output["five_mode_equivalence"]["passed"] else 1
        finally:
            pipeline.close()

    if args.command == "bench":
        pipeline = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            rule_ver = pipeline.accum.active_rule_version
            init_params = pipeline.accum.current_params
            report = pipeline.replay.run_streaming_benchmark(
                box_count=args.boxes,
                initial_params=init_params,
                rule_version=rule_ver,
                chunk_size=args.chunk_size,
                seed=args.seed,
            )
            print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
            return 0
        finally:
            pipeline.close()

    if args.command == "fault-replay":
        pipeline = MaltingCalibrationPipeline(db_path=":memory:")
        try:
            report = pipeline.run_fault_replay()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["all_passed"] else 1
        finally:
            pipeline.close()

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db": args.db,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())

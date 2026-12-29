"""Run throughput/latency/consistency benchmark for loopback, micro-sim, or live SMAPI bridge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stardeep.benchmark import benchmark_client, benchmark_loopback, benchmark_micro_sim
from stardeep.client import StarDeepBridgeClient


def main() -> None:
    parser = argparse.ArgumentParser(description="StarDeep Valley Benchmark Runner")
    parser.add_argument("--mode", choices=("loopback", "micro", "live", "all"), default="all")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=17890)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", default=str(ROOT / "docs" / "reports" / "latest_benchmark.json"))
    args = parser.parse_args()

    out: dict = {}
    if args.mode in ("loopback", "all"):
        out["loopback"] = benchmark_loopback(steps=args.steps)
    if args.mode in ("micro", "all"):
        out["micro_sim"] = benchmark_micro_sim()
    if args.mode == "live":
        with StarDeepBridgeClient(host=args.host, port=args.port) as client:
            out["live"] = benchmark_client(client, steps=args.steps, label="live_smapi_bridge")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved benchmark report to {out_path}")


if __name__ == "__main__":
    main()

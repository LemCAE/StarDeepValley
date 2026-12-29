"""Live integration probe against a running StarDeepBridge inside Stardew Valley."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stardeep.client import BridgeError, StarDeepBridgeClient
from stardeep.protocol import ActionLevel, AgentAction, ObservationScope, RunMode


def gpu_snapshot() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) == 4:
            return {
                "gpu_name": parts[0],
                "vram_used_mb": float(parts[1]),
                "vram_total_mb": float(parts[2]),
                "gpu_util_pct": float(parts[3]),
            }
    except Exception:
        pass
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=17890)
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--output", default=str(ROOT / "docs" / "reports" / "live_probe_report.json"))
    args = parser.parse_args()

    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu": gpu_snapshot()}
    with StarDeepBridgeClient(host=args.host, port=args.port, timeout=5.0) as client:
        report["hello"] = client.bridge_info
        report["heartbeat"] = client.heartbeat()
        report["state_minimal"] = client.get_state(ObservationScope.MINIMAL).model_dump(mode="json")
        report["state_compact"] = client.get_state(ObservationScope.COMPACT).model_dump(mode="json")
        report["metrics_initial"] = client.metrics()

        # Verify pause / step / resume / set_mode round-trips on live bridge
        report["pause_resp"] = client.pause()
        report["step_resp"] = client.step_ticks(5)
        report["resume_resp"] = client.resume()
        report["fast_forward_resp"] = client.set_mode(RunMode.FAST_FORWARD, speed_multiplier=4, skip_draw_every_n=0)
        report["turbo_resp"] = client.set_mode(RunMode.TURBO, speed_multiplier=8, skip_draw_every_n=10)
        report["realtime_restore"] = client.set_mode(RunMode.REALTIME, speed_multiplier=1, skip_draw_every_n=0)

        # Verify privileged reset is blocked when PrivilegedChannelEnabled=false
        try:
            client.reset()
            report["reset_guard"] = "UNEXPECTED_ALLOW"
        except BridgeError as exc:
            report["reset_guard"] = f"BLOCKED_AS_EXPECTED ({exc.code})"

        # Verify legal action execution rejects WORLD_NOT_READY cleanly on title screen
        res = client.submit_action(AgentAction(level=ActionLevel.A0_RAW, action_type="noop"))
        report["noop_action_on_title"] = res.model_dump(mode="json")

        # Live latency benchmark (main-thread marshalled get_state calls)
        client.rtt_samples_ms.clear()
        t0 = time.perf_counter()
        for _ in range(args.requests):
            client.get_state(ObservationScope.MINIMAL)
        elapsed = max(1e-6, time.perf_counter() - t0)
        arr = np.asarray(client.rtt_samples_ms, dtype=np.float64)
        report["live_get_state_benchmark"] = {
            "requests": args.requests,
            "elapsed_sec": round(elapsed, 4),
            "requests_per_sec": round(args.requests / elapsed, 2),
            "rtt_mean_ms": round(float(np.mean(arr)), 3),
            "rtt_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "rtt_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "rtt_p99_ms": round(float(np.percentile(arr, 99)), 3),
        }

        # Live heartbeat benchmark (IO-thread fast path)
        client.rtt_samples_ms.clear()
        t1 = time.perf_counter()
        for _ in range(args.requests):
            client.heartbeat()
        hb_elapsed = max(1e-6, time.perf_counter() - t1)
        hb_arr = np.asarray(client.rtt_samples_ms, dtype=np.float64)
        report["live_heartbeat_benchmark"] = {
            "requests": args.requests,
            "requests_per_sec": round(args.requests / hb_elapsed, 2),
            "rtt_p50_ms": round(float(np.percentile(hb_arr, 50)), 3),
            "rtt_p99_ms": round(float(np.percentile(hb_arr, 99)), 3),
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

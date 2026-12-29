"""Performance and determinism benchmark harness (loopback, micro-sim, or real game)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from typing import Any

import numpy as np

from stardeep.client import StarDeepBridgeClient
from stardeep.client.mock_server import MockBridgeServer
from stardeep.protocol import ActionLevel, AgentAction, ObservationScope, RunMode
from stardeep.sim import FishingConfig, FishingMicroSimulator, VectorizedFishingSim


def _query_gpu_stats() -> dict[str, Any]:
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


def _state_hash(state_dict: dict[str, Any]) -> str:
    relevant = {
        "tick": state_dict.get("tick"),
        "player_pos": (
            state_dict.get("player", {}).get("tile_x"),
            state_dict.get("player", {}).get("tile_y"),
            state_dict.get("player", {}).get("money"),
        ),
        "fishing": None,
    }
    f = state_dict.get("fishing")
    if isinstance(f, dict):
        relevant["fishing"] = (
            round(float(f.get("bobber_pos", 0.0)), 4),
            round(float(f.get("bobber_bar_pos", 0.0)), 4),
            round(float(f.get("distance_from_catching", 0.0)), 4),
        )
    blob = json.dumps(relevant, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _latency_summary(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def benchmark_client(client: StarDeepBridgeClient, steps: int = 300, *, label: str) -> dict[str, Any]:
    """Benchmark an already-connected bridge client across run modes."""
    results: dict[str, Any] = {
        "label": label,
        "steps_per_mode": steps,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pid": os.getpid(),
        "gpu": _query_gpu_stats(),
        "modes": {},
        "consistency": {},
    }
    mode_hashes: dict[str, str] = {}

    for mode, mult, skip in (
        (RunMode.REALTIME, 1, 0),
        (RunMode.STEP, 1, 0),
        (RunMode.FAST_FORWARD, 4, 0),
        (RunMode.TURBO, 8, 10),
    ):
        t_reset0 = time.perf_counter()
        client.reset()
        reset_ms = (time.perf_counter() - t_reset0) * 1000.0
        client.set_mode(mode, speed_multiplier=mult, skip_draw_every_n=skip)
        client.rtt_samples_ms.clear()

        t0 = time.perf_counter()
        ticks_total = 0
        for i in range(steps):
            action = AgentAction(
                level=ActionLevel.A0_RAW,
                action_type="hold_reel",
                params={"hold": (i % 6) < 3},
                repeat_ticks=1,
            )
            res = client.submit_action(action)
            ticks_total += max(1, res.ticks_elapsed)
            state = client.get_state(ObservationScope.FISHING)
        elapsed = max(1e-6, time.perf_counter() - t0)
        mode_hashes[mode.value] = _state_hash(state.model_dump(mode="json"))

        results["modes"][mode.value] = {
            "elapsed_sec": round(elapsed, 4),
            "env_steps_per_sec": round(steps / elapsed, 2),
            "logic_ticks_per_sec": round(ticks_total / elapsed, 2),
            "reset_ms": round(reset_ms, 3),
            "rtt": _latency_summary(client.rtt_samples_ms),
            "state_hash": mode_hashes[mode.value],
        }

    unique_hashes = set(mode_hashes.values())
    results["consistency"] = {
        "all_modes_identical": len(unique_hashes) == 1,
        "hashes": mode_hashes,
    }
    return results


def benchmark_loopback(steps: int = 300) -> dict[str, Any]:
    """Run TCP/NDJSON protocol benchmark against MockBridgeServer (clearly labeled as loopback)."""
    with MockBridgeServer(port=0, seed=42) as srv:
        client = StarDeepBridgeClient(host="127.0.0.1", port=srv.port)
        with client:
            return benchmark_client(client, steps=steps, label="loopback_mock_tcp_ndjson")


def benchmark_micro_sim(single_steps: int = 20000, vec_envs: int = 256, vec_steps: int = 1000) -> dict[str, Any]:
    """Benchmark single-instance and vectorized NumPy fishing micro-simulator."""
    sim = FishingMicroSimulator(FishingConfig(difficulty=50.0), seed=42)
    t0 = time.perf_counter()
    for i in range(single_steps):
        _, _, term, trunc, _ = sim.step((i % 5) < 2)
        if term or trunc:
            sim.reset(seed=i)
    single_elapsed = max(1e-6, time.perf_counter() - t0)

    vec = VectorizedFishingSim(num_envs=vec_envs, config=FishingConfig(difficulty=50.0), seed=42)
    rng = np.random.default_rng(42)
    t1 = time.perf_counter()
    for _ in range(vec_steps):
        actions = rng.integers(0, 2, size=vec_envs)
        vec.step(actions)
    vec_elapsed = max(1e-6, time.perf_counter() - t1)

    return {
        "label": "fishing_micro_simulator",
        "single_ticks_per_sec": round(single_steps / single_elapsed, 1),
        "single_elapsed_sec": round(single_elapsed, 4),
        "vectorized_num_envs": vec_envs,
        "vectorized_total_ticks": vec_envs * vec_steps,
        "vectorized_ticks_per_sec": round((vec_envs * vec_steps) / vec_elapsed, 1),
        "vectorized_elapsed_sec": round(vec_elapsed, 4),
    }

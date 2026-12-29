"""Phase 0.5 comprehensive live-game verification:
1. Export real SDV 1.6.15 crop/fish/object data for KnowledgeBase grounding.
2. Verify fixed BobberBar hold_reel input hook & calibrate physics constants against real ticks.
3. Run PDFishing across multiple fish species and fishing levels in real SDV 1.6.15.
4. Test cross-day rollover (Day 1 -> Day 2 -> Day 3).
5. Run sustained high-speed Turbo 64x soak test (exact wall duration recorded honestly).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stardeep.client import StarDeepBridgeClient
from stardeep.protocol import ActionLevel, AdminCommand, AgentAction, ObservationScope, RunMode
from stardeep.recording import TrajectoryHeader, TrajectoryRecorder, TrajectoryStep
from stardeep.sim import FishingConfig, validate_against_trajectory
from stardeep.skills import create_default_registry


def gpu_snapshot() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip()
        parts = [x.strip() for x in out.split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_mb": float(parts[1]),
            "vram_total_mb": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
        }
    except Exception:
        return {}


def wait_for_ticks(c: StarDeepBridgeClient, delta: int, base: int, timeout_s: float = 3.0) -> dict[str, Any]:
    end = time.perf_counter() + timeout_s
    m = c.metrics()
    while time.perf_counter() < end:
        if m["logic_ticks_total"] - base >= delta and m["pending_steps"] == 0:
            return m
        time.sleep(0.005)
        m = c.metrics()
    return m


def run_single_fish_trial(
    c: StarDeepBridgeClient,
    fish_id: str,
    fish_name: str,
    level: int,
    max_ticks: int = 1200,
    record_path: Path | None = None,
) -> dict[str, Any]:
    c.set_mode(RunMode.STEP, 1, 0)
    c.send_admin(
        AdminCommand(
            command_type="open_bobber_calibration",
            params={"fish_id": fish_id, "fish_size": 15.0, "fishing_level": level},
        )
    )
    skills = create_default_registry()
    pd = skills.get("fishing", "PDFishing")
    pd.reset()

    trace: list[dict[str, Any]] = []
    rec = TrajectoryRecorder(
        record_path,
        header=TrajectoryHeader(env_name="SDV_1.6.15_BobberBar", policy_name="PDFishing", metadata={"fish_id": fish_id, "level": level}),
    ) if record_path else None

    max_progress = 0.0
    min_bar_pos = 999.0
    saw_upward_accel = False
    outcome = "timeout"

    try:
        for t in range(max_ticks):
            st = c.get_state(ObservationScope.FISHING)
            if not st.fishing or not st.fishing.reeling:
                outcome = "fish_caught" if max_progress >= 0.9 else "fish_escaped"
                break
            f = st.fishing
            max_progress = max(max_progress, f.distance_from_catching)
            min_bar_pos = min(min_bar_pos, f.bobber_bar_pos)

            # First 40 ticks of Carp lv0 probe clean hold-up vs release physics
            if fish_id == "142" and level == 0 and t < 80:
                hold = (t >= 30 and t < 55)
                act = AgentAction(level=ActionLevel.A0_RAW, action_type="hold_reel", params={"hold": hold})
            else:
                act = pd.select_action(st)
                hold = bool(act.params.get("hold", False))

            if f.bobber_bar_speed < -0.5:
                saw_upward_accel = True

            trace.append({
                "tick": t,
                "bobber_pos": f.bobber_pos,
                "bobber_bar_pos": f.bobber_bar_pos,
                "bobber_bar_speed": f.bobber_bar_speed,
                "bobber_bar_height": f.bobber_bar_height,
                "bobber_in_bar": f.bobber_in_bar,
                "distance_from_catching": f.distance_from_catching,
                "hold": hold,
            })

            c.submit_action(act)
            base_t = c.metrics()["logic_ticks_total"]
            c.step_ticks(1)
            wait_for_ticks(c, 1, base_t, timeout_s=1.0)
            if rec is not None:
                st2 = c.get_state(ObservationScope.FISHING)
                rec.record(TrajectoryStep(
                    episode_id=1, step_index=t + 1, tick=st2.tick, duration_ticks=1,
                    state=st.model_dump(mode="json"), action=act.model_dump(mode="json"),
                    reward=0.0, next_state=st2.model_dump(mode="json"), skill_name="fishing",
                ))
    finally:
        if rec is not None:
            rec.close()
        c.submit_action(AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"))

    # Compute empirical acceleration (excluding boundary clamp and initial fade-in ticks)
    dv_hold, dv_rel, dv_hold_inbar, dv_rel_inbar = [], [], [], []
    max_bar = 568.0 - (trace[0]["bobber_bar_height"] if trace else 96.0)
    for a, b in zip(trace[:-1], trace[1:]):
        if a["tick"] < 25:
            continue
        if 1.0 < a["bobber_bar_pos"] < max_bar - 1.0 and 1.0 < b["bobber_bar_pos"] < max_bar - 1.0:
            dv = b["bobber_bar_speed"] - a["bobber_bar_speed"]
            if a["hold"]:
                (dv_hold_inbar if a["bobber_in_bar"] else dv_hold).append(dv)
            else:
                (dv_rel_inbar if a["bobber_in_bar"] else dv_rel).append(dv)

    # Validate simulator physics strictly on post-fade-in ticks
    post_fade = [x for x in trace if x["tick"] >= 25]
    sim_val = validate_against_trajectory(post_fade, FishingConfig(fishing_level=level))
    return {
        "fish_id": fish_id,
        "fish_name": fish_name,
        "fishing_level": level,
        "ticks": len(trace),
        "outcome": outcome,
        "max_progress": round(max_progress, 4),
        "min_bar_pos": round(min_bar_pos, 2),
        "saw_upward_accel": saw_upward_accel,
        "bar_height": trace[0]["bobber_bar_height"] if trace else None,
        "dv_hold_outbar": round(float(np.mean(dv_hold)), 5) if dv_hold else None,
        "dv_rel_outbar": round(float(np.mean(dv_rel)), 5) if dv_rel else None,
        "dv_hold_inbar": round(float(np.mean(dv_hold_inbar)), 5) if dv_hold_inbar else None,
        "dv_rel_inbar": round(float(np.mean(dv_rel_inbar)), 5) if dv_rel_inbar else None,
        "sim_validation_post_fade": sim_val,
    }


def main() -> None:
    report: dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu_start": gpu_snapshot()}
    with StarDeepBridgeClient(host="127.0.0.1", port=17890, timeout=15.0) as c:
        report["hello"] = c.bridge_info
        c.send_admin(AdminCommand(command_type="new_game", params={"farmer_name": "P05Bot", "farm_name": "P05Lab"}))
        for _ in range(40):
            if c.get_state(ObservationScope.MINIMAL).metadata.get("world_ready"):
                break
            time.sleep(0.5)
        for _ in range(4):
            if c.get_state(ObservationScope.MINIMAL).menu.active_menu:
                c.submit_action(AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"))
            time.sleep(0.2)

        # 1. Dump real SDV 1.6.15 game data
        dump_path = str(ROOT / "data" / "knowledge" / "sdv_1_6_15_raw_dump.json")
        report["game_data_dump"] = c.send_admin(AdminCommand(command_type="dump_game_data", params={"output_path": dump_path}))
        print("[OK] Dumped real SDV 1.6.15 data:", report["game_data_dump"], flush=True)

        # 2. Real BobberBar hold_reel & multi-fish / multi-level PDFishing tests
        trials = [
            ("142", "Carp", 0, ROOT / "data" / "trajectories" / "real_fish_carp_lv0.jsonl"),
            ("142", "Carp", 3, None),
            ("145", "Sunfish", 0, None),
            ("145", "Sunfish", 4, ROOT / "data" / "trajectories" / "real_fish_sunfish_lv4.jsonl"),
            ("136", "Largemouth Bass", 5, None),
            ("129", "Anchovy", 3, None),
        ]
        fish_results = []
        for fid, fname, lvl, rpath in trials:
            res = run_single_fish_trial(c, fid, fname, lvl, max_ticks=900, record_path=rpath)
            fish_results.append(res)
            print(f"[FISH] {fname} (lv{lvl}): {res['outcome']} ticks={res['ticks']} max_prog={res['max_progress']} min_bar={res['min_bar_pos']} dv_hold={res['dv_hold_outbar']} dv_rel={res['dv_rel_outbar']} mae_pos={res['sim_validation_post_fade']['pos_mae']}", flush=True)
        report["fishing_trials"] = fish_results

        # 3. Cross-day rollover check (Day 1 -> Day 2 -> Day 3)
        c.set_mode(RunMode.REALTIME, 1, 0)
        day_history = []
        st0 = c.get_state(ObservationScope.MINIMAL)
        day_history.append({"day": st0.time.day_of_month, "days_played": st0.time.days_played, "weather": st0.time.weather, "luck": st0.time.daily_luck})
        for step_day in range(2):
            c.send_admin(AdminCommand(command_type="advance_to_next_day"))
            c.set_mode(RunMode.TURBO, 16, -1)
            for _ in range(40):
                time.sleep(0.25)
                cur = c.get_state(ObservationScope.MINIMAL)
                if cur.time.days_played > day_history[-1]["days_played"]:
                    day_history.append({"day": cur.time.day_of_month, "days_played": cur.time.days_played, "weather": cur.time.weather, "luck": cur.time.daily_luck})
                    break
        report["cross_day_rollover"] = day_history
        print("[OK] Cross-day rollover:", day_history, flush=True)

        # 4. Sustained 30-second high-speed Turbo 64x zero-render soak test (exact wall duration)
        c.set_mode(RunMode.TURBO, 64, -1)
        soak_samples = []
        m_prev = c.metrics()
        t_start = time.perf_counter()
        t_prev = t_start
        for i in range(6):
            time.sleep(5.0)
            m_now = c.metrics()
            t_now = time.perf_counter()
            dt = max(1e-3, t_now - t_prev)
            d_ticks = m_now["logic_ticks_total"] - m_prev["logic_ticks_total"]
            sample = {
                "window_idx": i + 1,
                "elapsed_sec": round(t_now - t_start, 2),
                "ticks_in_window": d_ticks,
                "tps": round(d_ticks / dt, 1),
                "memory_mb": m_now["memory_mb"],
                "drawn": m_now["drawn_frames_total"] - m_prev["drawn_frames_total"],
                "skipped": m_now["skipped_frames_total"] - m_prev["skipped_frames_total"],
                "gpu": gpu_snapshot(),
            }
            soak_samples.append(sample)
            print(f"[SOAK {sample['elapsed_sec']:4.1f}s] {sample['tps']:9.1f} TPS | mem={sample['memory_mb']} MB | drawn={sample['drawn']} skipped={sample['skipped']}", flush=True)
            m_prev, t_prev = m_now, t_now
        report["soak_test_30s"] = soak_samples
        c.set_mode(RunMode.REALTIME, 1, 0)

    report["gpu_end"] = gpu_snapshot()
    out_path = ROOT / "docs" / "reports" / "phase05_live_verification.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Phase 0.5 report to {out_path}", flush=True)


if __name__ == "__main__":
    main()

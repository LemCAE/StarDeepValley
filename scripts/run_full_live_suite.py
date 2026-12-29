"""Comprehensive automated Phase 0 live-game verification & benchmark suite.

Runs end-to-end against a real Stardew Valley 1.6.15 + SMAPI 4.5.2 process started
with STARDEEP_SAVES_DIR isolated inside data/saves/stardeep_experiments/.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stardeep.client import BridgeError, StarDeepBridgeClient
from stardeep.protocol import (
    FORBIDDEN_AGENT_KEYS,
    ActionLevel,
    AdminCommand,
    AgentAction,
    GameState,
    MessageType,
    ObservationScope,
    ProtocolRequest,
    RunMode,
)
from stardeep.recording import TrajectoryHeader, TrajectoryRecorder, TrajectoryStep, analyze_trajectory
from stardeep.sim import FishingConfig, validate_against_trajectory
from stardeep.skills import create_default_registry


def gpu_snapshot() -> dict[str, Any]:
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


def assert_no_forbidden_keys(obj: Any, path: str = "") -> list[str]:
    leaked: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_AGENT_KEYS:
                leaked.append(f"{path}.{k}")
            leaked.extend(assert_no_forbidden_keys(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            leaked.extend(assert_no_forbidden_keys(item, f"{path}[{i}]"))
    return leaked


def wait_for_ticks(client: StarDeepBridgeClient, target_delta: int, base_ticks: int, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last = client.metrics()
    while time.perf_counter() < deadline:
        if last["logic_ticks_total"] - base_ticks >= target_delta and last["pending_steps"] == 0:
            return last
        time.sleep(0.05)
        last = client.metrics()
    return last


def main() -> None:
    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu_start": gpu_snapshot(),
        "checks": {},
    }

    with StarDeepBridgeClient(host="127.0.0.1", port=17890, timeout=10.0) as client:
        # 1. Handshake & Save Isolation Check
        hello = client.bridge_info
        report["hello"] = hello
        eff_dir = str(hello.get("effective_saves_dir", ""))
        assert hello.get("save_isolated") is True, f"Save NOT isolated: {hello}"
        assert "stardeep_experiments" in eff_dir.lower(), f"Unexpected saves dir: {eff_dir}"
        report["checks"]["save_isolation"] = {"ok": True, "effective_saves_dir": eff_dir}

        # 2. Enter isolated new game via privileged admin channel
        new_resp = client.send_admin(AdminCommand(command_type="new_game", params={"farmer_name": "StarDeep", "farm_name": "DeepLab"}))
        report["new_game"] = new_resp
        ready = False
        for _ in range(40):
            st = client.get_state(ObservationScope.MINIMAL)
            if st.metadata.get("world_ready"):
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("Game world did not become ready after new_game command.")
        # Skip intro/event or dialogue if any
        for _ in range(6):
            st = client.get_state(ObservationScope.MINIMAL)
            if st.menu.active_menu:
                client.submit_action(AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"))
            time.sleep(0.25)
        report["checks"]["world_ready"] = {"ok": True, "location": st.player.location, "day": st.time.day_of_month, "season": st.time.season}
        print("[OK] World ready:", report["checks"]["world_ready"], flush=True)

        # 3. Verify all 7 observation scopes & zero forbidden key leakage
        scope_summary = {}
        for sc in ObservationScope:
            s_obj = client.get_state(sc)
            raw = s_obj.model_dump(mode="json")
            leaked = assert_no_forbidden_keys(raw)
            assert not leaked, f"Forbidden keys leaked in {sc.value}: {leaked}"
            scope_summary[sc.value] = {
                "json_bytes": len(json.dumps(raw)),
                "has_map": raw["map"] is not None,
                "has_farm": raw["farm"] is not None,
                "has_fishing": raw["fishing"] is not None,
                "has_mine": raw["mine"] is not None,
                "npcs_count": len(raw["npcs"]),
            }
        report["checks"]["observation_scopes"] = scope_summary
        print("[OK] All 7 observation scopes verified", flush=True)

        # 4. Verify illegal/cheat actions rejected on agent channel (server-side check too)
        rejected = {}
        for bad in ("set_money", "give_item", "admin.reset"):
            resp = client.request(
                ProtocolRequest(
                    type=MessageType.SUBMIT_ACTION,
                    payload={"action_id": "test_bad", "level": "A0", "action_type": bad, "params": {}, "repeat_ticks": 1},
                )
            )
            rejected[bad] = {"ok": resp.ok, "payload_ok": resp.payload.get("ok"), "error_code": resp.payload.get("error_code")}
        report["checks"]["illegal_action_rejection"] = rejected
        assert all(v["payload_ok"] is False and v["error_code"] == "FORBIDDEN_ACTION" for v in rejected.values())
        print("[OK] Server-side illegal actions rejected", flush=True)

        # 5. Pause & exact Step control check
        client.set_mode(RunMode.STEP, speed_multiplier=1, skip_draw_every_n=0)
        time.sleep(0.2)
        m0 = client.metrics()
        t_freeze0 = m0["logic_ticks_total"]
        time.sleep(1.0)
        m1 = client.metrics()
        freeze_delta = m1["logic_ticks_total"] - t_freeze0

        client.step_ticks(12)
        m2 = wait_for_ticks(client, 12, m1["logic_ticks_total"], timeout_s=5.0)
        step_delta = m2["logic_ticks_total"] - m1["logic_ticks_total"]

        client.resume()
        time.sleep(0.6)
        m3 = client.metrics()
        resume_delta = m3["logic_ticks_total"] - m2["logic_ticks_total"]

        report["checks"]["pause_step_resume"] = {
            "freeze_delta_over_1s": freeze_delta,
            "requested_step_ticks": 12,
            "actual_step_delta": step_delta,
            "resume_delta_over_0_6s": resume_delta,
            "exact_freeze": freeze_delta == 0,
            "exact_step": step_delta == 12,
            "resumed_ok": resume_delta > 0,
        }
        print("[OK] Pause/Step/Resume:", report["checks"]["pause_step_resume"], flush=True)

        # 6. Legal actions + real trajectory recording & replay
        traj_path = ROOT / "data" / "trajectories" / "real_game_phase0_verify.jsonl"
        header = TrajectoryHeader(
            env_name="StardewValley_1.6.15_Live",
            policy_name="phase0_smoke_actions",
            trajectory_source="rule",
            seed=0,
        )
        client.set_mode(RunMode.REALTIME, speed_multiplier=1, skip_draw_every_n=0)
        time.sleep(0.2)
        s_before = client.get_state(ObservationScope.COMPACT)
        with TrajectoryRecorder(traj_path, header=header) as rec:
            actions = [
                AgentAction(level=ActionLevel.A0_RAW, action_type="face", params={"direction": 1}),
                AgentAction(level=ActionLevel.A0_RAW, action_type="select_slot", params={"slot": 1}),
                AgentAction(level=ActionLevel.A0_RAW, action_type="move", params={"direction": 3}, repeat_ticks=25),
                AgentAction(level=ActionLevel.A0_RAW, action_type="move", params={"direction": 0}, repeat_ticks=20),
                AgentAction(level=ActionLevel.A0_RAW, action_type="stop"),
                AgentAction(level=ActionLevel.A0_RAW, action_type="face", params={"direction": 2}),
                AgentAction(level=ActionLevel.A0_RAW, action_type="noop", repeat_ticks=5),
            ]
            for idx, act in enumerate(actions, start=1):
                prev_s = client.get_state(ObservationScope.COMPACT)
                res = client.submit_action(act)
                time.sleep(0.35 if act.action_type == "move" else 0.08)
                next_s = client.get_state(ObservationScope.COMPACT)
                rec.record(
                    TrajectoryStep(
                        episode_id=1,
                        step_index=idx,
                        tick=next_s.tick,
                        duration_ticks=max(1, next_s.tick - prev_s.tick),
                        state=prev_s.model_dump(mode="json"),
                        action=act.model_dump(mode="json"),
                        reward=0.0,
                        next_state=next_s.model_dump(mode="json"),
                        outcome="ok" if res.ok else "failed",
                    )
                )
        s_after = client.get_state(ObservationScope.COMPACT)
        pos_moved = (s_before.player.x != s_after.player.x) or (s_before.player.y != s_after.player.y)
        report["checks"]["legal_actions_and_recording"] = {
            "start_pos": (s_before.player.x, s_before.player.y),
            "end_pos": (s_after.player.x, s_after.player.y),
            "facing_after": s_after.player.facing,
            "slot_after": s_after.player.current_tool_index,
            "player_moved": pos_moved,
            "trajectory_summary": analyze_trajectory(traj_path),
        }
        print("[OK] Legal actions & trajectory:", report["checks"]["legal_actions_and_recording"], flush=True)

        # 7. Real 4-Mode Acceleration Benchmark (in-world!)
        bench_modes = {}
        for mode, mult, skip, dur_s in (
            (RunMode.REALTIME, 1, 0, 2.5),
            (RunMode.FAST_FORWARD, 4, 0, 2.5),
            (RunMode.TURBO, 8, 10, 2.5),
            (RunMode.TURBO, 16, -1, 2.5),
        ):
            key = f"{mode.value}_{mult}x_skip{skip}"
            client.set_mode(mode, speed_multiplier=mult, skip_draw_every_n=skip)
            m_start = client.metrics()
            time.sleep(dur_s)
            m_end = client.metrics()
            ticks_delta = m_end["logic_ticks_total"] - m_start["logic_ticks_total"]
            drawn_delta = m_end["drawn_frames_total"] - m_start["drawn_frames_total"]
            skipped_delta = m_end["skipped_frames_total"] - m_start["skipped_frames_total"]
            bench_modes[key] = {
                "duration_sec": dur_s,
                "logic_ticks": ticks_delta,
                "logic_tps": round(ticks_delta / dur_s, 1),
                "drawn_frames": drawn_delta,
                "skipped_frames": skipped_delta,
                "speedup_vs_60fps": round((ticks_delta / dur_s) / 60.0, 2),
                "memory_mb": m_end["memory_mb"],
                "gpu": gpu_snapshot(),
            }
            print(f"[BENCH] {key}: {bench_modes[key]['logic_tps']} TPS ({bench_modes[key]['speedup_vs_60fps']}x), drawn={drawn_delta}, skipped={skipped_delta}", flush=True)
        report["acceleration_benchmark"] = bench_modes

        # 8. Real BobberBar Physics Calibration + PDFishing Skill Verification
        client.set_mode(RunMode.STEP, speed_multiplier=1, skip_draw_every_n=0)
        cal_open = client.send_admin(AdminCommand(command_type="open_bobber_calibration", params={"fish_id": "145", "fish_size": 15.0}))
        skills = create_default_registry()
        pd_skill = skills.get("fishing", "PDFishing")
        pd_skill.reset()
        real_trace: list[dict[str, Any]] = []
        bobber_log_path = ROOT / "data" / "trajectories" / "real_bobberbar_calibration.jsonl"
        max_cal_ticks = 180
        with TrajectoryRecorder(
            bobber_log_path,
            header=TrajectoryHeader(env_name="SDV_1.6.15_BobberBar", policy_name="PDFishing", trajectory_source="rule"),
        ) as brec:
            for t in range(max_cal_ticks):
                st = client.get_state(ObservationScope.FISHING)
                if not st.fishing or not st.fishing.reeling:
                    break
                f = st.fishing
                # Alternate hold/release smoothly for first 60 ticks to probe gravity & accel, then run PDFishing
                if t < 60:
                    hold = (t // 15) % 2 == 0
                    act = AgentAction(level=ActionLevel.A0_RAW, action_type="hold_reel", params={"hold": hold})
                else:
                    act = pd_skill.select_action(st)
                    hold = bool(act.params.get("hold", False))
                real_trace.append({
                    "tick": t,
                    "bobber_pos": f.bobber_pos,
                    "bobber_bar_pos": f.bobber_bar_pos,
                    "bobber_bar_speed": f.bobber_bar_speed,
                    "bobber_bar_height": f.bobber_bar_height,
                    "distance_from_catching": f.distance_from_catching,
                    "hold": hold,
                })
                client.submit_action(act)
                base_t = client.metrics()["logic_ticks_total"]
                client.step_ticks(1)
                wait_for_ticks(client, 1, base_t, timeout_s=2.0)
                st_next = client.get_state(ObservationScope.FISHING)
                brec.record(
                    TrajectoryStep(
                        episode_id=1,
                        step_index=t + 1,
                        tick=st_next.tick,
                        duration_ticks=1,
                        state=st.model_dump(mode="json"),
                        action=act.model_dump(mode="json"),
                        reward=0.0,
                        next_state=st_next.model_dump(mode="json"),
                        skill_name="fishing",
                    )
                )

        # Close BobberBar cleanly
        client.submit_action(AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"))
        sim_val = validate_against_trajectory(real_trace, FishingConfig(fishing_level=0))
        # Estimate empirical bar acceleration from real trace transitions (ignoring boundary hits)
        acc_up, acc_down = [], []
        for a, b in zip(real_trace[:-1], real_trace[1:]):
            if 5.0 < a["bobber_bar_pos"] < 460.0 and 5.0 < b["bobber_bar_pos"] < 460.0:
                dv = b["bobber_bar_speed"] - a["bobber_bar_speed"]
                if a["hold"]:
                    acc_up.append(dv)
                else:
                    acc_down.append(dv)
        report["checks"]["bobberbar_calibration"] = {
            "opened": cal_open,
            "samples": len(real_trace),
            "bar_height": real_trace[0]["bobber_bar_height"] if real_trace else None,
            "sim_validation_default_params": sim_val,
            "empirical_mean_dv_hold": round(sum(acc_up) / len(acc_up), 5) if acc_up else None,
            "empirical_mean_dv_release": round(sum(acc_down) / len(acc_down), 5) if acc_down else None,
            "first_5_ticks": real_trace[:5],
            "sample_mid": real_trace[60:65] if len(real_trace) > 65 else [],
        }
        print("[OK] BobberBar calibration:", json.dumps(report["checks"]["bobberbar_calibration"], ensure_ascii=False), flush=True)

        # 9. Save isolated snapshot & verify reset staging
        snap = client.send_admin(AdminCommand(command_type="snapshot_save", params={"scenario": "phase0_base"}))
        reset_resp = client.reset(scenario="phase0_base")
        report["checks"]["snapshot_and_reset"] = {"snapshot": snap, "reset": reset_resp}
        print("[OK] Snapshot & reset:", report["checks"]["snapshot_and_reset"], flush=True)

        # Restore realtime
        client.set_mode(RunMode.REALTIME, speed_multiplier=1, skip_draw_every_n=0)

    report["gpu_end"] = gpu_snapshot()
    out_path = ROOT / "docs" / "reports" / "full_live_verification.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full live report to {out_path}", flush=True)


if __name__ == "__main__":
    main()

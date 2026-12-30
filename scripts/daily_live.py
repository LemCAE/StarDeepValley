"""D13+ isolated launcher: legitimate sleep, render vs headless, save reload continuity."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any

from stardeep.client import BridgeError, StarDeepBridgeClient
from stardeep.protocol import AdminCommand, AgentAction, ObservationScope, RunMode
from stardeep.recording.day_ledger import RunJournal, inventory_multiset, sha256_dir, sha256_file
from stardeep.skills.daily import SleepCancelSkill, SleepNightSkill, validate_save_folder_name

MAX_PARALLEL_WORKERS = 2
MIN_COLD_START_INTERVAL_S = 15.0
_LAUNCH_LOCK = threading.Lock()
_LAST_LAUNCH_MONO = 0.0


def validate_worker_count(workers: int) -> int:
    """Enforce R2 cap: formal runs allow at most 2 independent SMAPI workers."""
    w = int(workers)
    if w < 1 or w > MAX_PARALLEL_WORKERS:
        raise ValueError(f"workers={w} out of R2-approved range [1, {MAX_PARALLEL_WORKERS}]")
    return w


def _acquire_cold_start_slot(min_interval_s: float = MIN_COLD_START_INTERVAL_S) -> float:
    """Serialize SMAPI cold starts across threads & processes with >=15s spacing."""
    global _LAST_LAUNCH_MONO
    with _LAUNCH_LOCK:
        # Cross-process advisory timestamp under RUNS/.smapi_last_launch.txt
        RUNS.mkdir(parents=True, exist_ok=True)
        stamp_file = RUNS / ".smapi_last_launch.txt"
        now_wall = time.time()
        last_wall = 0.0
        try:
            if stamp_file.exists():
                last_wall = float(stamp_file.read_text(encoding="utf-8").strip())
        except Exception:
            last_wall = 0.0
        wait_mono = max(0.0, min_interval_s - (time.monotonic() - _LAST_LAUNCH_MONO)) if _LAST_LAUNCH_MONO > 0 else 0.0
        wait_wall = max(0.0, min_interval_s - (now_wall - last_wall)) if last_wall > 0 else 0.0
        wait_s = max(wait_mono, wait_wall)
        if wait_s > 0:
            time.sleep(wait_s)
        _LAST_LAUNCH_MONO = time.monotonic()
        stamp_file.write_text(f"{time.time():.3f}", encoding="utf-8")
        return round(wait_s, 2)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/experiments/runs"
GAME = Path(r"D:\Steam\steamapps\common\Stardew Valley")
BRIDGE = ROOT / "mods/StarDeepBridge"
EXPECTED_GAME_VER = "1.6.15"
EXPECTED_SMAPI_VER = "4.5.2"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _code_fingerprint() -> dict[str, str]:
    targets = [
        BRIDGE / "bin/Release/StarDeepBridge.dll",
        Path(__file__),
        ROOT / "src/stardeep/skills/daily.py",
        ROOT / "src/stardeep/recording/day_ledger.py",
        ROOT / "src/stardeep/protocol/actions.py",
        ROOT / "src/stardeep/protocol/states.py",
        ROOT / "src/stardeep/client/bridge_client.py",
    ]
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in targets if p.exists()}


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


@contextmanager
def isolated_session(
    folder: Path,
    *,
    skip_draw_every_n: int = 0,
    create_new_game: bool = True,
    farmer_name: str = "D13",
    farm_name: str = "D13Lab",
    load_folder: str | None = None,
    lock_admin_after_handoff: bool = True,
    startup_timeout_s: float = 90.0,
    local_map_radius: int = 10,
):
    """Launch an isolated SMAPI instance strictly pointing to folder/saves/active."""
    folder = folder.resolve()
    mod = folder / "mods/StarDeepBridge"
    saves = folder / "saves"
    active = saves / "active"
    mod.mkdir(parents=True, exist_ok=True)
    active.mkdir(parents=True, exist_ok=True)

    for name in ("StarDeepBridge.dll", "manifest.json"):
        shutil.copyfile(BRIDGE / "bin/Release" / name, mod / name)

    port = _free_port()
    config = json.loads((BRIDGE / "config.json").read_text(encoding="utf-8"))
    config.update(
        Host="127.0.0.1",
        Port=port,
        IsolatedSavesDir=str(saves),
        PersonalSavesGuard=True,
        PrivilegedChannelEnabled=True,
        LocalMapWindowRadius=local_map_radius,
    )
    cfg_path = mod / "config.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    client = StarDeepBridgeClient(port=port, max_reconnect_attempts=1, timeout=20.0)
    proc = None
    try:
        stagger_waited_s = _acquire_cold_start_slot()
        env = dict(os.environ, STARDEEP_SAVES_DIR=str(saves))
        proc = subprocess.Popen(
            [str(GAME / "StardewModdingAPI.exe"), "--mods-path", str(mod.parent)],
            cwd=GAME,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        deadline = time.monotonic() + startup_timeout_s
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Isolated SMAPI startup failed (exit={proc.poll()})")
            try:
                hello = client.connect()
                break
            except (ConnectionRefusedError, OSError):
                time.sleep(0.25)

        eff = Path(hello["effective_saves_dir"]).resolve()
        if not (
            hello.get("save_isolated")
            and eff == active.resolve()
            and hello.get("game_version") == EXPECTED_GAME_VER
            and hello.get("smapi_version") == EXPECTED_SMAPI_VER
        ):
            raise RuntimeError(f"Isolation check failed: {hello}")

        (folder / "hello.json").write_text(json.dumps(hello, indent=2), encoding="utf-8")

        if load_folder is not None:
            safe_name = validate_save_folder_name(load_folder)
            if not (active / safe_name).is_dir():
                raise RuntimeError(f"Load target missing inside isolated active dir: {safe_name}")
            client.send_admin(AdminCommand(command_type="load_save", params={"folder": safe_name}))
        elif create_new_game:
            client.send_admin(
                AdminCommand(
                    command_type="new_game",
                    params={"farmer_name": farmer_name, "farm_name": farm_name},
                )
            )
        else:
            raise ValueError("Either create_new_game or load_folder must be specified")

        # Wait until world ready — do NOT blindly send close_menu!
        w_deadline = time.monotonic() + startup_timeout_s
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"Game exited during world load (exit={proc.poll()})")
            st = client.get_state(ObservationScope.FARMING)
            if st.metadata.get("world_ready") and st.metadata.get("save_stage") == "ready" and st.player.can_move:
                break
            if time.monotonic() > w_deadline:
                raise TimeoutError(f"World not ready in {startup_timeout_s}s: menu={st.menu.active_menu}, meta={st.metadata}")
            time.sleep(0.2)

        metrics = client.set_mode(RunMode.STEP, 1, skip_draw_every_n)
        if not metrics.get("harmony_applied") or not metrics.get("paused"):
            raise RuntimeError(f"Step gating failed: {metrics}")

        admin_reject_test: dict[str, Any] = {
            "tested": False,
            "lock_ok": False,
            "agent_action_rejected": False,
            "cold_start_wait_s": stagger_waited_s,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if lock_admin_after_handoff:
            lock_resp = client.send_admin(AdminCommand(command_type="lock_admin"))
            admin_reject_test["lock_ok"] = bool(lock_resp.get("admin_locked"))
            if not admin_reject_test["lock_ok"]:
                (folder / "admin_lock.json").write_text(json.dumps(admin_reject_test, indent=2), encoding="utf-8")
                raise RuntimeError(f"SECURITY VIOLATION: lock_admin did not lock admin channel: {lock_resp}")
            try:
                client.send_admin(AdminCommand(command_type="advance_to_next_day"))
                raise RuntimeError("SECURITY VIOLATION: admin command succeeded after lock_admin!")
            except BridgeError as exc:
                admin_reject_test["admin_after_lock_code"] = exc.code
                admin_reject_test["tested"] = (exc.code == "ADMIN_LOCKED")
            if not admin_reject_test["tested"]:
                (folder / "admin_lock.json").write_text(json.dumps(admin_reject_test, indent=2), encoding="utf-8")
                raise RuntimeError(f"SECURITY VIOLATION: unexpected admin error code after lock: {admin_reject_test}")
            # Also verify Python AgentAction rejects admin names locally before transport
            try:
                AgentAction(action_type="advance_to_next_day")
                raise RuntimeError("SECURITY VIOLATION: AgentAction accepted advance_to_next_day!")
            except Exception as exc:
                admin_reject_test["agent_action_rejected"] = True
                admin_reject_test["agent_action_error"] = str(exc)[:120]
            (folder / "admin_lock.json").write_text(json.dumps(admin_reject_test, indent=2), encoding="utf-8")

        yield client, hello, admin_reject_test
    finally:
        # Never force-kill while saving or when save state is UNKNOWN!
        save_state_known_idle = False
        save_check_error: str | None = None
        try:
            if client.connected:
                wait_save_end = time.monotonic() + 45.0
                while time.monotonic() < wait_save_end:
                    st = client.get_state(ObservationScope.MINIMAL)
                    meta = st.metadata or {}
                    if "is_saving" in meta and not meta.get("is_saving") and meta.get("save_stage") != "saving":
                        save_state_known_idle = True
                        break
                    time.sleep(0.25)
        except Exception as exc:
            save_check_error = f"{type(exc).__name__}:{exc}"
        client.close()
        if proc is not None and proc.poll() is None:
            if save_state_known_idle or proc.poll() is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            else:
                # Graceful terminate request only; NEVER force-kill when save state is unknown/active!
                (folder / "shutdown_warning.json").write_text(
                    json.dumps({"save_state_known_idle": False, "error": save_check_error, "action": "graceful_terminate_only_no_kill"}, indent=2),
                    encoding="utf-8",
                )
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    # Leave explicit marker instead of hard-killing an uncertain write!
                    pass
        config["PrivilegedChannelEnabled"] = False
        cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def _extract_persistent_state(state: Any) -> dict[str, Any]:
    inv = inventory_multiset([i.model_dump() for i in state.player.inventory])
    crops = sorted(
        (c.tile_x, c.tile_y, c.crop_id, c.phase, c.days_in_phase, c.watered, c.dead)
        for c in (state.farm.crops if state.farm else [])
    )
    shipping = sorted(
        (it.get("item_id"), it.get("quality"), it.get("quantity"))
        for it in (state.farm.shipping_bin_items if state.farm else [])
    )
    return {
        "name": state.player.name,
        "year": state.time.year,
        "season": state.time.season,
        "day_of_month": state.time.day_of_month,
        "days_played": state.time.days_played,
        "money": state.player.money,
        "total_earnings": state.player.total_earnings,
        "skills": state.player.skills.model_dump(),
        "inventory_multiset": {f"{k[0]}@q{k[1]}": v for k, v in sorted(inv.items())},
        "tilled_count": len(state.farm.tilled_tiles) if state.farm else 0,
        "watered_count": len(state.farm.watered_tiles) if state.farm else 0,
        "crops": crops,
        "shipping_bin": shipping,
        "save_folder_name": state.metadata.get("save_folder_name"),
    }


def _verify_reload(src_dir: Path, reload_dir: Path, expected_state: dict[str, Any]) -> dict[str, Any]:
    active_src = src_dir / "saves/active"
    subfolders = [p for p in active_src.iterdir() if p.is_dir()]
    if not subfolders:
        return {"ok": False, "reason": "no_autosave_folder_found"}
    save_src = subfolders[0]
    save_name = validate_save_folder_name(save_src.name)
    src_hashes = sha256_dir(save_src)

    dst_active = reload_dir / "saves/active"
    dst_active.mkdir(parents=True, exist_ok=True)
    save_dst = dst_active / save_name
    shutil.copytree(save_src, save_dst)
    dst_hashes = sha256_dir(save_dst)
    if src_hashes != dst_hashes:
        return {"ok": False, "reason": "hash_mismatch_after_copy"}

    with isolated_session(
        reload_dir,
        skip_draw_every_n=0,
        create_new_game=False,
        load_folder=save_name,
        lock_admin_after_handoff=True,
    ) as (client, hello, reject_test):
        st = client.get_state_strict(ObservationScope.FARMING)
        loaded_state = _extract_persistent_state(st)
        diffs: dict[str, Any] = {}
        for k in ("name", "year", "season", "day_of_month", "days_played", "money", "total_earnings", "skills", "inventory_multiset", "tilled_count", "watered_count", "crops", "shipping_bin"):
            if loaded_state[k] != expected_state[k]:
                diffs[k] = {"expected": expected_state[k], "loaded": loaded_state[k]}
        return {
            "ok": len(diffs) == 0 and bool(reject_test.get("tested")),
            "save_name": save_name,
            "file_count": len(src_hashes),
            "hash_match": True,
            "diffs": diffs,
            "expected": expected_state,
            "loaded": loaded_state,
            "loaded_location": st.player.location,
            "loaded_pos": [round(st.player.x, 1), round(st.player.y, 1)],
            "loaded_tick": st.tick,
            "admin_reject_test": reject_test,
        }


def run_d13_root(
    root_folder: Path,
    *,
    run_id: str,
    nights: int,
    skip_draw_every_n: int,
    do_cancel_control: bool,
    do_reload: bool,
    wait_batch_ticks: int = 5,
    farmer_name: str = "D13",
) -> dict[str, Any]:
    journal = RunJournal(root_folder)
    manifest = {
        "run_id": run_id,
        "package": "D13",
        "git_head": _git_head(),
        "skip_draw_every_n": skip_draw_every_n,
        "nights": nights,
        "do_cancel_control": do_cancel_control,
        "do_reload": do_reload,
        "wait_batch_ticks": wait_batch_ticks,
        "code_hashes": _code_fingerprint(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    journal.write_manifest(manifest)

    result: dict[str, Any] = {
        "run_id": run_id,
        "skip_draw_every_n": skip_draw_every_n,
        "ok": False,
        "cancel_control": None,
        "nights": [],
        "reload": None,
        "admin_reject_test": None,
        "error": None,
    }
    persistent_before_reload: dict[str, Any] | None = None
    try:
        with isolated_session(
            root_folder,
            skip_draw_every_n=skip_draw_every_n,
            create_new_game=True,
            farmer_name=farmer_name,
            farm_name=f"{farmer_name}Lab",
            lock_admin_after_handoff=True,
        ) as (client, hello, reject_test):
            result["admin_reject_test"] = reject_test
            if do_cancel_control:
                cancel_res = SleepCancelSkill(journal, run_id).run(client, episode="cancel_control")
                result["cancel_control"] = cancel_res
                print(f"[{run_id}] cancel_control ok={cancel_res['ok']} reason={cancel_res.get('reason')}", flush=True)
                if not cancel_res["ok"]:
                    result["error"] = f"cancel_control_failed:{cancel_res.get('reason')}"
                    return result

            for n in range(1, nights + 1):
                night_res = SleepNightSkill(
                    journal, run_id, wait_batch_ticks=wait_batch_ticks
                ).run(client, episode=f"night_{n}")
                result["nights"].append(night_res)
                print(
                    f"[{run_id}] night_{n} ok={night_res['ok']} wall={night_res.get('wall_s')}s "
                    f"wait_ticks={night_res.get('wait_ticks')} drifts={night_res.get('tick_drifts')} "
                    f"reasons={night_res.get('verify', {}).get('reasons', night_res.get('reason'))}",
                    flush=True,
                )
                if not night_res["ok"]:
                    result["error"] = f"night_{n}_failed:{night_res.get('reason') or night_res.get('verify', {}).get('reasons')}"
                    return result

            st_final = client.get_state_strict(ObservationScope.FARMING)
            persistent_before_reload = _extract_persistent_state(st_final)
            result["final_persistent"] = persistent_before_reload

        if do_reload and persistent_before_reload is not None:
            reload_folder = root_folder / "reload_check"
            reload_res = _verify_reload(root_folder, reload_folder, persistent_before_reload)
            result["reload"] = reload_res
            print(f"[{run_id}] reload ok={reload_res['ok']} diffs={list(reload_res.get('diffs', {}).keys())}", flush=True)
            if not reload_res["ok"]:
                result["error"] = f"reload_failed:{reload_res.get('reason') or list(reload_res.get('diffs', {}).keys())}"
                return result

        result["ok"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}:{exc}"
        print(f"[{run_id}] ERROR: {result['error']}", flush=True)
    finally:
        (root_folder / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--package", choices=["D13"], required=True)
    parser.add_argument("--stage", choices=["pilot", "validation", "confirm"], required=True)
    parser.add_argument("--manifest", type=Path, help="Frozen manifest path required for --stage confirm")
    parser.add_argument("--skip-draw", type=int, default=0, help="0=rendered, -1=headless")
    parser.add_argument("--nights", type=int, default=1)
    parser.add_argument("--wait-batch", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    validate_save_folder_name(args.session)
    session_dir = RUNS / args.session

    if args.stage == "confirm":
        if not args.manifest or not args.manifest.exists():
            parser.error("--stage confirm requires an existing --manifest frozen.json")
        frozen = json.loads(args.manifest.read_text(encoding="utf-8"))
        current_hashes = _code_fingerprint()
        if frozen.get("code_hashes") != current_hashes:
            raise RuntimeError("Frozen code hash mismatch! Refusing confirm run.")
        if session_dir.exists() and not args.resume:
            raise RuntimeError(f"Confirm session ID already occupied: {session_dir}")
        session_dir.mkdir(parents=True, exist_ok=True)
        roots = frozen["roots"]
        skip_draw = int(frozen["skip_draw_every_n"])
        wait_batch = int(frozen["wait_batch_ticks"])
        nights = int(frozen["nights"])
        consumed_file = session_dir / "consumed.jsonl"
        consumed: set[str] = set()
        if args.resume and consumed_file.exists():
            for line in consumed_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    consumed.add(json.loads(line)["root_id"])
        summary_results = []
        for idx, root_spec in enumerate(roots, 1):
            rid = root_spec["root_id"]
            if rid in consumed:
                print(f"[confirm] skipping already consumed {rid}", flush=True)
                continue
            rdir = session_dir / rid
            if rdir.exists():
                raise RuntimeError(f"Unconsumed root dir already exists: {rdir}")
            res = run_d13_root(
                rdir,
                run_id=rid,
                nights=nights,
                skip_draw_every_n=skip_draw,
                do_cancel_control=True,
                do_reload=bool(root_spec.get("reload", False)),
                wait_batch_ticks=wait_batch,
                farmer_name=f"D13c{idx}",
            )
            with consumed_file.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps({"root_id": rid, "ok": res["ok"], "error": res.get("error")}) + "\n")
            summary_results.append(res)
        (session_dir / "summary.json").write_text(
            json.dumps({"session": args.session, "frozen_manifest": str(args.manifest), "results": summary_results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ok_count = sum(1 for r in summary_results if r["ok"])
        print(f"[confirm] DONE {ok_count}/{len(summary_results)} roots passed", flush=True)
        sys.exit(0 if ok_count == len(summary_results) and len(summary_results) > 0 else 1)

    if session_dir.exists():
        raise RuntimeError(f"Session ID already occupied: {session_dir}")
    session_dir.mkdir(parents=True, exist_ok=False)

    if args.stage == "pilot":
        res = run_d13_root(
            session_dir / "root_1",
            run_id=f"{args.session}_r1",
            nights=args.nights,
            skip_draw_every_n=args.skip_draw,
            do_cancel_control=True,
            do_reload=True,
            wait_batch_ticks=args.wait_batch,
            farmer_name="D13p",
        )
        (session_dir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if res["ok"] else 1)

    if args.stage == "validation":
        # Compare rendered (skip_draw=0) vs headless (skip_draw=-1) on 2 independent B roots.
        r_rendered = run_d13_root(
            session_dir / "rendered",
            run_id=f"{args.session}_rendered",
            nights=2,
            skip_draw_every_n=0,
            do_cancel_control=True,
            do_reload=True,
            wait_batch_ticks=args.wait_batch,
            farmer_name="D13vr",
        )
        r_headless = run_d13_root(
            session_dir / "headless",
            run_id=f"{args.session}_headless",
            nights=2,
            skip_draw_every_n=-1,
            do_cancel_control=True,
            do_reload=True,
            wait_batch_ticks=args.wait_batch,
            farmer_name="D13vh",
        )
        val_summary = {
            "session": args.session,
            "rendered_ok": r_rendered["ok"],
            "headless_ok": r_headless["ok"],
            "rendered": r_rendered,
            "headless": r_headless,
        }
        (session_dir / "summary.json").write_text(json.dumps(val_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        chosen = 0 if (r_rendered["ok"] and not r_headless["ok"]) else (-1 if r_headless["ok"] else 0)
        frozen = {
            "package": "D13",
            "version": "v1",
            "source_validation": args.session,
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(),
            "code_hashes": _code_fingerprint(),
            "skip_draw_every_n": chosen,
            "nights": 2,
            "wait_batch_ticks": args.wait_batch,
            "roots": [
                {"root_id": f"D13c_{i}", "stream": 161303, "reload": i in (1, 3, 5)}
                for i in range(1, 7)
            ],
        }
        (session_dir / "frozen.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[validation] rendered={r_rendered['ok']} headless={r_headless['ok']} chosen_skip_draw={chosen}", flush=True)
        sys.exit(0 if (r_rendered["ok"] or r_headless["ok"]) else 1)


if __name__ == "__main__":
    main()

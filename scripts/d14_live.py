"""D14: Parsnip seed-to-payout, wet-night growth vs calendar, and independent cash/item ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np

from daily_live import (
    BRIDGE,
    EXPECTED_GAME_VER,
    EXPECTED_SMAPI_VER,
    GAME,
    ROOT,
    RUNS,
    _code_fingerprint as _d13_code_fingerprint,
    _extract_persistent_state,
    _free_port,
    _git_head,
)
from stardeep.client import BridgeError, StarDeepBridgeClient
from stardeep.knowledge.crops import regular_offers
from stardeep.protocol import ActionLevel, AdminCommand, AgentAction, ObservationScope, RunMode
from stardeep.recording.day_ledger import DayLedger, RunJournal, inventory_multiset, sha256_dir, sha256_file
from stardeep.skills.daily import (
    SleepNightSkill,
    _advance_and_read,
    _snapshot_summary,
    _submit_and_step,
    bfs_next_dir,
    validate_save_folder_name,
)

PLOT_TILES = [(56, 20), (57, 20), (58, 20), (59, 20)]
PARSNIP_SEED = "(O)472"
PARSNIP_HARVEST = "(O)24"
HOE_ID = "(T)Hoe"
CAN_ID = "(T)WateringCan"


def _code_hashes() -> dict[str, str]:
    hashes = _d13_code_fingerprint()
    hashes[Path(__file__).relative_to(ROOT).as_posix()] = sha256_file(Path(__file__))
    return hashes


def _crop_at(state: Any, tile: tuple[int, int]) -> dict[str, Any] | None:
    if not state.farm:
        return None
    for c in state.farm.crops:
        if (c.tile_x, c.tile_y) == tile:
            return {
                "tile": list(tile),
                "crop_id": c.crop_id,
                "harvest_item_id": c.harvest_item_id,
                "seed_id": c.seed_id,
                "phase": c.phase,
                "days_in_phase": c.days_in_phase,
                "phase_days": list(c.phase_days),
                "full_grown": c.full_grown,
                "fertilizer": c.fertilizer,
                "watered": c.watered,
                "ready_to_harvest": c.ready_to_harvest,
                "dead": c.dead,
            }
    return None


def _item_qty(state: Any, item_id: str) -> int:
    return sum(i.quantity for i in state.player.inventory if i.item_id == item_id)


def _bin_qty(state: Any, item_id: str) -> int:
    if not state.farm:
        return 0
    return sum(int(i.get("quantity", 0)) for i in state.farm.shipping_bin_items if i.get("item_id") == item_id)


def _bin_multiset(state: Any) -> dict[str, int]:
    if not state.farm:
        return {}
    ms = inventory_multiset(state.farm.shipping_bin_items)
    return {f"{k[0]}@q{k[1]}": v for k, v in sorted(ms.items())}


def _inv_multiset(state: Any) -> dict[str, int]:
    ms = inventory_multiset([i.model_dump() for i in state.player.inventory])
    return {f"{k[0]}@q{k[1]}": v for k, v in sorted(ms.items())}


def _walk_to_pixel_target(
    client: Any,
    journal: RunJournal,
    run_id: str,
    episode: str,
    day: int,
    target_tile: tuple[int, int],
    *,
    tol_px: float = 6.0,
    max_steps: int = 80,
) -> Any:
    """Navigate using observed passable_grid BFS then pixel-align to target_tile center (64*x, 64*y+16)."""
    scope = ObservationScope.FARMING
    tx, ty = target_tile
    goal_px = 64.0 * tx
    goal_py = 64.0 * ty + 16.0
    state = client.get_state_strict(scope)
    expected_loc = state.player.location
    stalls = 0
    last_px = (state.player.x, state.player.y)

    for _ in range(max_steps):
        if state.player.location != expected_loc:
            return state
        dx = goal_px - state.player.x
        dy = goal_py - state.player.y
        if abs(dx) <= tol_px and abs(dy) <= tol_px:
            return state

        pos = (state.player.tile_x, state.player.tile_y)
        if pos != target_tile:
            step = bfs_next_dir(state, {target_tile}, allow_goal_blocked=True)
            if step is not None:
                d, n = step
                dist_px = abs(dx) + abs(dy)
                if dist_px > 96:
                    ticks = min(12, max(2, int(round(min(64.0 * n, dist_px) / 5.28))))
                else:
                    ticks = min(6, max(1, int(round(dist_px / 5.28))))
            else:
                if abs(dx) >= abs(dy):
                    d = 1 if dx > 0 else 3
                    ticks = min(6, max(1, int(round(abs(dx) / 5.28))))
                else:
                    d = 2 if dy > 0 else 0
                    ticks = min(6, max(1, int(round(abs(dy) / 5.28))))
        else:
            if abs(dx) > tol_px:
                d = 1 if dx > 0 else 3
                ticks = min(6, max(1, int(round(abs(dx) / 5.28))))
            else:
                d = 2 if dy > 0 else 0
                ticks = min(6, max(1, int(round(abs(dy) / 5.28))))

        state, _, _ = _submit_and_step(
            client,
            AgentAction(action_type="move", params={"direction": d}, repeat_ticks=ticks),
            journal, run_id=run_id, episode=episode, day=day, scope=scope,
        )
        cur_px = (state.player.x, state.player.y)
        if abs(cur_px[0] - last_px[0]) < 0.5 and abs(cur_px[1] - last_px[1]) < 0.5:
            stalls += 1
            if stalls >= 4:
                # Try orthogonal nudge once to clear tile edge snag
                alt = (d + 1) % 4
                state, _, _ = _submit_and_step(
                    client,
                    AgentAction(action_type="move", params={"direction": alt}, repeat_ticks=3),
                    journal, run_id=run_id, episode=episode, day=day, scope=scope,
                )
                stalls = 0
        else:
            stalls = 0
        last_px = cur_px
    return state


def _select_item_slot(client: Any, journal: RunJournal, run_id: str, episode: str, day: int, item_id: str) -> tuple[Any, bool]:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    slot = next((i.slot for i in st.player.inventory if i.item_id == item_id), None)
    if slot is None:
        return st, False
    if st.player.current_tool_index == slot:
        return st, True
    st, res, _ = _submit_and_step(
        client,
        AgentAction(action_type="select_slot", params={"slot": slot}),
        journal, run_id=run_id, episode=episode, day=day, scope=scope,
    )
    return st, res.ok


def _face_dir(client: Any, journal: RunJournal, run_id: str, episode: str, day: int, direction: int) -> Any:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    if st.player.facing == direction:
        return st
    st, _, _ = _submit_and_step(
        client,
        AgentAction(action_type="face", params={"direction": direction}),
        journal, run_id=run_id, episode=episode, day=day, scope=scope,
    )
    return st


def _wait_tool_idle(client: Any, journal: RunJournal, run_id: str, episode: str, day: int) -> Any:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    for _ in range(30):
        if not st.player.using_tool and st.player.can_move:
            return st
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="noop", repeat_ticks=2),
            journal, run_id=run_id, episode=episode, day=day, scope=scope,
        )
    return st


def _till_and_plant(client: Any, journal: RunJournal, run_id: str, day: int, tile: tuple[int, int]) -> bool:
    scope = ObservationScope.FARMING
    ep = f"day{day}_plant_{tile[0]}_{tile[1]}"
    stance = (tile[0], tile[1] + 1)
    st = _walk_to_pixel_target(client, journal, run_id, ep, day, stance, tol_px=6.0)
    st = _face_dir(client, journal, run_id, ep, day, 0)
    if tile not in st.farm.tilled_tiles:
        st, ok = _select_item_slot(client, journal, run_id, ep, day, HOE_ID)
        if not ok:
            return False
        for _ in range(2):
            if tile in st.farm.tilled_tiles:
                break
            st, _, _ = _submit_and_step(
                client, AgentAction(action_type="use_tool", repeat_ticks=31),
                journal, run_id=run_id, episode=ep, day=day, scope=scope,
            )
            st = _wait_tool_idle(client, journal, run_id, ep, day)
        if tile not in st.farm.tilled_tiles:
            return False
    if _crop_at(st, tile) is None:
        st, ok = _select_item_slot(client, journal, run_id, ep, day, PARSNIP_SEED)
        if not ok:
            return False
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="plant_seed"),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
    return _crop_at(st, tile) is not None


def _water_plot(client: Any, journal: RunJournal, run_id: str, day: int, tile: tuple[int, int]) -> tuple[bool, int]:
    scope = ObservationScope.FARMING
    ep = f"day{day}_water_{tile[0]}_{tile[1]}"
    st = client.get_state_strict(scope)
    if tile in st.farm.watered_tiles:
        return True, 0
    w_before = st.player.water_left or 0
    stance = (tile[0], tile[1] + 1)
    st = _walk_to_pixel_target(client, journal, run_id, ep, day, stance, tol_px=6.0)
    st = _face_dir(client, journal, run_id, ep, day, 0)
    st, ok = _select_item_slot(client, journal, run_id, ep, day, CAN_ID)
    if not ok:
        return False, 0
    for _ in range(2):
        if tile in st.farm.watered_tiles:
            break
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="use_tool", repeat_ticks=42),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        st = _wait_tool_idle(client, journal, run_id, ep, day)
    w_after = st.player.water_left or 0
    return (tile in st.farm.watered_tiles), max(0, w_before - w_after)


def _interact_plot(client: Any, journal: RunJournal, run_id: str, day: int, tile: tuple[int, int], ep: str) -> tuple[Any, dict[str, int], dict[str, int]]:
    scope = ObservationScope.FARMING
    stance = (tile[0], tile[1] + 1)
    st = _walk_to_pixel_target(client, journal, run_id, ep, day, stance, tol_px=6.0)
    st = _face_dir(client, journal, run_id, ep, day, 0)
    inv_before = inventory_multiset([i.model_dump() for i in st.player.inventory])
    st, _, _ = _submit_and_step(
        client, AgentAction(action_type="interact"),
        journal, run_id=run_id, episode=ep, day=day, scope=scope,
    )
    st = _wait_tool_idle(client, journal, run_id, ep, day)
    inv_after = inventory_multiset([i.model_dump() for i in st.player.inventory])
    return st, inv_before, inv_after


def _ship_parsnips(
    client: Any,
    journal: RunJournal,
    ledger: DayLedger,
    run_id: str,
    day: int,
    *,
    keep_in_bag: int = 0,
) -> list[dict[str, Any]]:
    scope = ObservationScope.FARMING
    ep = f"day{day}_ship"
    st = client.get_state_strict(scope)
    if not st.farm.shipping_bin_location:
        raise RuntimeError("Missing shipping_bin_location")
    bx, by = st.farm.shipping_bin_location
    stance = (bx, by + 1)
    shipped_events: list[dict[str, Any]] = []
    seq = 1
    for _ in range(10):
        st = client.get_state_strict(scope)
        cur_total = _item_qty(st, PARSNIP_HARVEST)
        if cur_total <= keep_in_bag:
            break
        # Find a parsnip stack
        stack = next((i for i in st.player.inventory if i.item_id == PARSNIP_HARVEST and i.quantity > 0), None)
        if stack is None:
            break
        st = _walk_to_pixel_target(client, journal, run_id, ep, day, stance, tol_px=8.0)
        st = _face_dir(client, journal, run_id, ep, day, 0)
        st, ok = _select_item_slot(client, journal, run_id, ep, day, PARSNIP_HARVEST)
        if not ok:
            break
        inv_before = inventory_multiset([i.model_dump() for i in st.player.inventory])
        bin_before = inventory_multiset(st.farm.shipping_bin_items)
        st, _, _ = _submit_and_step(
            client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="ship_held"),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        inv_after = inventory_multiset([i.model_dump() for i in st.player.inventory])
        bin_after = inventory_multiset(st.farm.shipping_bin_items)
        # Compute exact delta per (item_id, quality)
        items_in = []
        for key in set(bin_before) | set(bin_after):
            db = bin_after.get(key, 0) - bin_before.get(key, 0)
            di = inv_before.get(key, 0) - inv_after.get(key, 0)
            if db != di:
                raise RuntimeError(f"Ship mismatch for {key}: bin_delta={db}, inv_delta={di}")
            if db > 0:
                items_in.append([key[0], key[1], db])
        if items_in:
            ev = {
                "event_id": f"{run_id}_d{day}_ship_{seq}",
                "day": day,
                "seq": seq,
                "kind": "ship_in",
                "cash_delta": 0,
                "items_in": items_in,
                "items_out": [],
                "evidence_tick": st.tick,
                "meta": {"bin_tile": [bx, by]},
            }
            ledger.record_event(ev)
            shipped_events.append(ev)
            seq += 1
        else:
            break
    return shipped_events


def _enter_farmhouse(client: Any, journal: RunJournal, run_id: str, day: int) -> Any:
    scope = ObservationScope.FARMING
    ep = f"day{day}_enter_house"
    st = client.get_state_strict(scope)
    if st.player.location == "FarmHouse":
        return st
    hx, hy = st.farm.farmhouse_entry
    # Walk to doorstep just south of entry, tightly center X on doorway, then step UP into door.
    st = _walk_to_pixel_target(client, journal, run_id, ep, day, (hx, hy + 1), tol_px=6.0)
    door_x = 64.0 * hx
    for attempt in range(15):
        if st.player.location == "FarmHouse":
            return st
        if abs(st.player.x - door_x) > 2.0:
            d_x = 1 if st.player.x < door_x else 3
            st, _, _ = _submit_and_step(
                client, AgentAction(action_type="move", params={"direction": d_x}, repeat_ticks=1),
                journal, run_id=run_id, episode=ep, day=day, scope=scope,
            )
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="move", params={"direction": 0}, repeat_ticks=6),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        if st.player.location != "FarmHouse":
            st, _, _ = _submit_and_step(
                client, AgentAction(action_type="interact"),
                journal, run_id=run_id, episode=ep, day=day, scope=scope,
            )
    # Wait briefly if fading into FarmHouse
    for _ in range(20):
        st, _ = _advance_and_read(client, 3, scope=scope)
        if st.player.location == "FarmHouse" and st.player.can_move and not st.metadata.get("fade_to_black"):
            return st
    raise RuntimeError(f"Failed to enter FarmHouse from ({st.player.tile_x},{st.player.tile_y}) loc={st.player.location}")


def _exit_farmhouse(client: Any, journal: RunJournal, run_id: str, day: int) -> Any:
    scope = ObservationScope.FARMING
    ep = f"day{day}_exit_house"
    st = client.get_state_strict(scope)
    if st.player.location == "Farm":
        return st
    farm_warps = [w for w in st.map.warps if w.get("target_name") == "Farm"]
    if not farm_warps:
        raise RuntimeError("No Farm warp found inside FarmHouse")
    wx, wy = int(farm_warps[0]["x"]), int(farm_warps[0]["y"])
    st = _walk_to_pixel_target(client, journal, run_id, ep, day, (wx, wy - 1), tol_px=8.0)
    for _ in range(15):
        if st.player.location == "Farm":
            break
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="move", params={"direction": 2}, repeat_ticks=6),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
    for _ in range(20):
        if st.player.location == "Farm" and st.player.can_move and not st.metadata.get("fade_to_black"):
            break
        st, _ = _advance_and_read(client, 3, scope=scope)
    if st.player.location != "Farm":
        raise RuntimeError(f"Failed to exit FarmHouse loc={st.player.location} tile=({st.player.tile_x},{st.player.tile_y})")
    # Clear the farmhouse porch stairs south before horizontal pathing.
    if st.farm and st.farm.farmhouse_entry:
        hx, hy = st.farm.farmhouse_entry
        if abs(st.player.tile_x - hx) <= 1 and st.player.tile_y == hy:
            for _ in range(3):
                st, _, _ = _submit_and_step(
                    client, AgentAction(action_type="move", params={"direction": 2}, repeat_ticks=10),
                    journal, run_id=run_id, episode=ep, day=day, scope=scope,
                )
                if st.player.tile_y >= hy + 2:
                    break
    return st


def _snapshot_plots(state: Any, group_map: dict[tuple[int, int], str], water_sources: dict[tuple[int, int], str]) -> list[dict[str, Any]]:
    rows = []
    for t in PLOT_TILES:
        c = _crop_at(state, t)
        rows.append({
            "tile": list(t),
            "group": group_map[t],
            "tilled": list(t) in [[x, y] for x, y in (state.farm.tilled_tiles if state.farm else [])],
            "tile_watered": list(t) in [[x, y] for x, y in (state.farm.watered_tiles if state.farm else [])],
            "water_source": water_sources.get(t, "dry"),
            "crop": c,
        })
    return rows


def _launch_d14_session(folder: Path, farmer_name: str, load_folder: str | None = None):
    """Launch isolated SMAPI instance, prepare one-time D14 A-class trial if new, then lock_admin."""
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
        LocalMapWindowRadius=24,
    )
    cfg_path = mod / "config.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    import os, subprocess
    from contextlib import contextmanager

    @contextmanager
    def _ctx():
        client = StarDeepBridgeClient(port=port, max_reconnect_attempts=1, timeout=20.0)
        proc = None
        try:
            proc = subprocess.Popen(
                [str(GAME / "StardewModdingAPI.exe"), "--mods-path", str(mod.parent)],
                cwd=GAME,
                env=dict(os.environ, STARDEEP_SAVES_DIR=str(saves)),
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            dl = time.monotonic() + 90.0
            while True:
                if proc.poll() is not None or time.monotonic() > dl:
                    raise RuntimeError(f"SMAPI startup failed exit={proc.poll()}")
                try:
                    hello = client.connect()
                    break
                except (ConnectionRefusedError, OSError):
                    time.sleep(0.25)
            eff = Path(hello["effective_saves_dir"]).resolve()
            if not (hello.get("save_isolated") and eff == active.resolve()
                    and hello.get("game_version") == EXPECTED_GAME_VER
                    and hello.get("smapi_version") == EXPECTED_SMAPI_VER):
                raise RuntimeError(f"Isolation failed: {hello}")

            if load_folder is not None:
                safe = validate_save_folder_name(load_folder)
                client.send_admin(AdminCommand(command_type="load_save", params={"folder": safe}))
            else:
                client.send_admin(AdminCommand(command_type="new_game", params={"farmer_name": farmer_name, "farm_name": f"{farmer_name}Lab"}))

            wdl = time.monotonic() + 90.0
            while True:
                st = client.get_state(ObservationScope.FARMING)
                if st.metadata.get("world_ready") and st.metadata.get("save_stage") == "ready" and st.player.can_move:
                    break
                if time.monotonic() > wdl:
                    raise TimeoutError(f"World not ready: {st.metadata}")
                time.sleep(0.2)

            metrics = client.set_mode(RunMode.STEP, 1, 0)
            if not metrics.get("harmony_applied") or not metrics.get("paused"):
                raise RuntimeError(f"Step gating failed: {metrics}")

            fixture_info: dict[str, Any] = {}
            if load_folder is None:
                # One-time A-class setup BEFORE lock_admin
                r1 = client.send_admin(AdminCommand(command_type="prepare_farm_trial", params={"d14": True}))
                if r1.get("stage") == "entering":
                    for _ in range(30):
                        _advance_and_read(client, 2, scope=ObservationScope.FARMING)
                        st = client.get_state(ObservationScope.FARMING)
                        if st.player.location == "Farm" and st.player.can_move:
                            break
                    r1 = client.send_admin(AdminCommand(command_type="prepare_farm_trial", params={"d14": True}))
                if r1.get("stage") != "ready":
                    raise RuntimeError(f"prepare_farm_trial failed: {r1}")
                # Wait until warp fade-in completely finishes before handing control to the agent.
                for _ in range(40):
                    st_f = client.get_state(ObservationScope.FARMING)
                    if not st_f.metadata.get("fade_to_black") and st_f.metadata.get("save_stage") == "ready" and st_f.player.can_move:
                        break
                    _advance_and_read(client, 3, scope=ObservationScope.FARMING)
                fixture_info = dict(r1)

            lock_resp = client.send_admin(AdminCommand(command_type="lock_admin"))
            try:
                client.send_admin(AdminCommand(command_type="advance_to_next_day"))
                raise RuntimeError("SECURITY VIOLATION: admin succeeded after lock!")
            except BridgeError as exc:
                reject_code = exc.code
            yield client, hello, fixture_info, {"lock_ok": bool(lock_resp.get("admin_locked")), "admin_after_lock_code": reject_code}
        finally:
            try:
                if client.connected:
                    wait_dl = time.monotonic() + 30.0
                    while time.monotonic() < wait_dl:
                        st = client.get_state(ObservationScope.MINIMAL)
                        if not st.metadata.get("is_saving"):
                            break
                        time.sleep(0.25)
            except Exception:
                pass
            client.close()
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            config["PrivilegedChannelEnabled"] = False
            cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    return _ctx()


def run_d14_root(
    root_folder: Path,
    *,
    run_id: str,
    seed: int,
    do_crop_reload: bool,
    do_immature_control: bool,
    do_hold_in_bag_control: bool,
    farmer_name: str = "D14",
) -> dict[str, Any]:
    journal = RunJournal(root_folder)
    ledger = DayLedger(root_id=run_id, branch="main")
    rng = random.Random(seed)
    # Assign 2 control + 2 skip_first_dry interleaved (avoid both skips adjacent if possible)
    if rng.random() < 0.5:
        labels = ["control", "skip", "control", "skip"]
    else:
        labels = ["skip", "control", "skip", "control"]
    group_map = {t: lbl for t, lbl in zip(PLOT_TILES, labels)}
    offer = regular_offers()["spring"]["472"]

    manifest = {
        "run_id": run_id,
        "package": "D14",
        "scenario_class": "A",
        "git_head": _git_head(),
        "seed": seed,
        "group_map": {f"{k[0]},{k[1]}": v for k, v in group_map.items()},
        "parsnip_offer": {"seed_id": offer.seed_id, "growth": offer.growth, "price": offer.price, "sell": offer.sell},
        "do_crop_reload": do_crop_reload,
        "do_immature_control": do_immature_control,
        "do_hold_in_bag_control": do_hold_in_bag_control,
        "code_hashes": _code_hashes(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    journal.write_manifest(manifest)

    result: dict[str, Any] = {
        "run_id": run_id,
        "ok": False,
        "group_map": manifest["group_map"],
        "days": [],
        "ledger_reconcile": [],
        "wet_night_accuracy": {},
        "controls": {},
        "crop_reload": None,
        "error": None,
    }
    crop_snap_dir = root_folder / "crop_snap_day2"
    crop_snap_expected: dict[str, Any] | None = None
    crop_snap_save_name: str | None = None

    try:
        with _launch_d14_session(root_folder, farmer_name=farmer_name) as (client, hello, fixture_info, reject_info):
            manifest["fixture_info"] = fixture_info
            manifest["admin_reject"] = reject_info
            journal.write_manifest(manifest)

            st0 = client.get_state_strict(ObservationScope.FARMING)
            opening_inv = _inv_multiset(st0)
            opening_money = st0.player.money
            result["opening"] = {"money": opening_money, "inv": opening_inv, "bin": _bin_multiset(st0), "day": st0.time.days_played}

            skipped_done = False
            held_once = False
            immature_tested = False
            wet_history: dict[tuple[int, int], dict[int, int]] = {t: {} for t in PLOT_TILES}
            maturity_day: dict[tuple[int, int], int] = {}
            harvested_tiles: set[tuple[int, int]] = set()
            all_paid_out_day: int | None = None
            cash_morning_by_day: dict[int, int] = {st0.time.days_played: opening_money}
            total_harvested_qty = 0
            total_shipped_qty = 0
            total_payout_g = 0

            for _ in range(8):
                st = client.get_state_strict(ObservationScope.FARMING)
                day = st.time.days_played
                if st.player.location != "Farm":
                    st = _exit_farmhouse(client, journal, run_id, day)
                cash_morning = st.player.money
                cash_morning_by_day[day] = cash_morning
                is_rain = bool(st.time.is_raining)
                water_sources: dict[tuple[int, int], str] = {}
                for t in PLOT_TILES:
                    if is_rain and t in st.farm.watered_tiles:
                        water_sources[t] = "rain"
                    elif t in st.farm.watered_tiles:
                        water_sources[t] = "already_wet"
                    else:
                        water_sources[t] = "dry"
                wake_plots = _snapshot_plots(st, group_map, water_sources)

                # If yesterday was the payout of all 4 parsnips, we already ran 1 empty-bin night? Stop after confirming e_d=0.
                if all_paid_out_day is not None and day >= all_paid_out_day + 1:
                    result["days"].append({
                        "day": day,
                        "weather": st.time.weather,
                        "is_raining": is_rain,
                        "cash_morning": cash_morning,
                        "wake_plots": wake_plots,
                        "note": "post_payout_empty_bin_verified",
                    })
                    break

                # Day 1: till and plant all 4 plots.
                if day == 1:
                    for t in PLOT_TILES:
                        ok_p = _till_and_plant(client, journal, run_id, day, t)
                        if not ok_p:
                            raise RuntimeError(f"Failed to till/plant {t}")
                    st = client.get_state_strict(ObservationScope.FARMING)

                # Immature crop negative control (once, when at least one unharvested crop is immature).
                if do_immature_control and not immature_tested and day >= 5:
                    imm = [t for t in PLOT_TILES if t not in harvested_tiles and (_crop_at(st, t) or {}).get("ready_to_harvest") is False]
                    if imm:
                        ti = imm[0]
                        _, inv_b, inv_a = _interact_plot(client, journal, run_id, day, ti, f"day{day}_immature_ctrl")
                        still_there = _crop_at(client.get_state_strict(ObservationScope.FARMING), ti) is not None
                        result["controls"]["immature_interact"] = {
                            "day": day, "tile": list(ti), "inv_unchanged": (inv_b == inv_a), "crop_preserved": still_there,
                            "ok": (inv_b == inv_a) and still_there,
                        }
                        immature_tested = True
                        st = client.get_state_strict(ObservationScope.FARMING)

                # Harvest any ready crops!
                harvested_today = []
                for t in PLOT_TILES:
                    if t in harvested_tiles:
                        continue
                    c = _crop_at(st, t)
                    if c and c["ready_to_harvest"] and not c["dead"]:
                        maturity_day[t] = day
                        st, inv_b, inv_a = _interact_plot(client, journal, run_id, day, t, f"day{day}_harvest_{t[0]}_{t[1]}")
                        gained = sum(inv_a.get(k, 0) - inv_b.get(k, 0) for k in inv_a if k[0] == PARSNIP_HARVEST)
                        after_c = _crop_at(st, t)
                        if gained >= 1 and after_c is None:
                            harvested_tiles.add(t)
                            total_harvested_qty += gained
                            harvested_today.append({"tile": list(t), "gained": gained, "group": group_map[t]})
                        else:
                            raise RuntimeError(f"Harvest failed on {t}: gained={gained}, crop_after={after_c}")

                # Water unharvested crops (skip the 2 'skip' plots on the first dry growth day!).
                watered_today = []
                skip_this_day = (not skipped_done) and (not is_rain)
                st = client.get_state_strict(ObservationScope.FARMING)
                for t in PLOT_TILES:
                    if t in harvested_tiles:
                        continue
                    if is_rain:
                        water_sources[t] = "rain"
                        continue
                    if t in st.farm.watered_tiles:
                        water_sources[t] = "already_wet"
                        continue
                    if skip_this_day and group_map[t] == "skip":
                        water_sources[t] = "skipped_control"
                        continue
                    ok_w, used = _water_plot(client, journal, run_id, day, t)
                    if not ok_w:
                        raise RuntimeError(f"Watering failed on {t} day {day}")
                    water_sources[t] = "manual"
                    watered_today.append({"tile": list(t), "water_used": used})
                if skip_this_day:
                    skipped_done = True

                # Ship harvested parsnips (optionally holding 1 overnight in validation control).
                keep = 0
                if do_hold_in_bag_control and not held_once and _item_qty(client.get_state_strict(ObservationScope.FARMING), PARSNIP_HARVEST) >= 1:
                    keep = 1
                    held_once = True
                    result["controls"]["hold_in_bag_day"] = day
                ship_evs = _ship_parsnips(client, journal, ledger, run_id, day, keep_in_bag=keep)
                for ev in ship_evs:
                    total_shipped_qty += sum(x[2] for x in ev["items_in"])

                # Pre-sleep observation (ONLY pre-sleep w_it predicts tonight's growth!).
                st_pre = client.get_state_strict(ObservationScope.FARMING)
                pre_sleep_plots = _snapshot_plots(st_pre, group_map, water_sources)
                for t in PLOT_TILES:
                    if t not in harvested_tiles:
                        c = _crop_at(st_pre, t)
                        if c is not None:
                            wet_history[t][day] = 1 if c["watered"] else 0

                # Walk home and sleep legally via D13 SleepNightSkill.
                _enter_farmhouse(client, journal, run_id, day)
                night_res = SleepNightSkill(journal, run_id, wait_batch_ticks=5).run(client, episode=f"d14_night_{day}")
                if not night_res["ok"]:
                    raise RuntimeError(f"Sleep failed night {day}: {night_res.get('reason') or night_res.get('verify', {}).get('reasons')}")

                # Record ShippingMenu payout event if shown.
                payout_today = 0
                ship_menus = [m for m in night_res.get("menus_handled", []) if m.get("menu") == "ShippingMenu"]
                for idx_m, m in enumerate(ship_menus, 1):
                    totals = m.get("totals", [])
                    total_val = int(totals[5]) if len(totals) > 5 else 0
                    items_out = [[it["item_id"], int(it["quality"]), int(it["quantity"])] for it in m.get("items", [])]
                    ledger.record_event({
                        "event_id": f"{run_id}_d{day}_payout_{idx_m}",
                        "day": day,
                        "seq": 100 + idx_m,
                        "kind": "shipping_payout",
                        "cash_delta": total_val,
                        "items_in": [],
                        "items_out": items_out,
                        "evidence_tick": m.get("tick"),
                        "meta": {"totals": totals},
                    })
                    payout_today += total_val
                    total_payout_g += total_val

                # Morning reconciliation (before exiting house, cash is settled).
                st_morn = client.get_state_strict(ObservationScope.FARMING)
                rec = ledger.reconcile_day(day=day, cash_morning=cash_morning, cash_next_morning=st_morn.player.money)
                result["ledger_reconcile"].append(rec)
                if rec["e_d"] != 0:
                    raise RuntimeError(f"LEDGER ERROR day {day}: e_d={rec['e_d']} rec={rec}")

                # Capture Day 2 growing-crop autosave snapshot right after saved event completed.
                if do_crop_reload and day == 2 and crop_snap_expected is None:
                    active_src = root_folder / "saves/active"
                    subs = [p for p in active_src.iterdir() if p.is_dir()]
                    if subs:
                        crop_snap_save_name = subs[0].name
                        shutil.copytree(subs[0], crop_snap_dir)
                        assert sha256_dir(subs[0]) == sha256_dir(crop_snap_dir)
                        crop_snap_expected = _extract_persistent_state(st_morn)

                result["days"].append({
                    "day": day,
                    "weather": st.time.weather,
                    "is_raining": is_rain,
                    "cash_morning": cash_morning,
                    "cash_next_morning": st_morn.player.money,
                    "payout_today": payout_today,
                    "harvested_today": harvested_today,
                    "watered_today": watered_today,
                    "wake_plots": wake_plots,
                    "pre_sleep_plots": pre_sleep_plots,
                    "night_wall_s": night_res["wall_s"],
                    "night_drifts": night_res["tick_drifts"],
                    "bin_after_payout": _bin_multiset(st_morn),
                })
                print(
                    f"[{run_id}] day={day} weather={st.time.weather} harv={len(harvested_today)} "
                    f"ship_evs={len(ship_evs)} payout={payout_today}G e_d={rec['e_d']} "
                    f"cash={cash_morning}->{st_morn.player.money} night={night_res['wall_s']}s",
                    flush=True,
                )

                if len(harvested_tiles) == len(PLOT_TILES) and total_shipped_qty == total_harvested_qty and len(ledger.bin_balance()) == 0:
                    if all_paid_out_day is None:
                        all_paid_out_day = day + 1

        # Verify Day 2 crop-bearing autosave reload in separate isolated dir after main process closed!
        if do_crop_reload and crop_snap_expected is not None and crop_snap_save_name is not None:
            reload_dir = root_folder / "reload_crop_check"
            rd_active = reload_dir / "saves/active"
            rd_active.mkdir(parents=True, exist_ok=True)
            shutil.copytree(crop_snap_dir, rd_active / crop_snap_save_name)
            with _launch_d14_session(reload_dir, farmer_name=farmer_name, load_folder=crop_snap_save_name) as (rc, _, _, rrej):
                rst = rc.get_state_strict(ObservationScope.FARMING)
                loaded = _extract_persistent_state(rst)
                diffs = {}
                for k in ("name", "year", "season", "day_of_month", "days_played", "money", "total_earnings", "skills", "inventory_multiset", "tilled_count", "watered_count", "crops", "shipping_bin"):
                    if loaded[k] != crop_snap_expected[k]:
                        diffs[k] = {"expected": crop_snap_expected[k], "loaded": loaded[k]}
                result["crop_reload"] = {
                    "ok": len(diffs) == 0 and bool(rrej.get("lock_ok")),
                    "save_name": crop_snap_save_name,
                    "crop_count": len(loaded["crops"]),
                    "diffs": diffs,
                    "loaded_crops": loaded["crops"],
                }
                print(f"[{run_id}] crop_reload ok={result['crop_reload']['ok']} crops={len(loaded['crops'])} diffs={list(diffs.keys())}", flush=True)

        # Evaluate wet-night vs calendar maturity rule across all 4 plots.
        plot_eval = []
        wet_exact = 0
        cal_exact = 0
        has_contrast = False
        ctrl_days = []
        skip_days = []
        for t in PLOT_TILES:
            obs_d = maturity_day.get(t)
            acc = 0
            pred_wet = None
            for d in sorted(wet_history[t]):
                acc += wet_history[t][d]
                if acc >= offer.growth:
                    pred_wet = d + 1
                    break
            pred_cal = 1 + offer.growth
            if obs_d is not None:
                if pred_wet == obs_d:
                    wet_exact += 1
                if pred_cal == obs_d:
                    cal_exact += 1
                if group_map[t] == "control":
                    ctrl_days.append(obs_d)
                else:
                    skip_days.append(obs_d)
            plot_eval.append({
                "tile": list(t),
                "group": group_map[t],
                "wet_history": wet_history[t],
                "obs_maturity_day": obs_d,
                "pred_wet_day": pred_wet,
                "pred_cal_day": pred_cal,
                "wet_ae": None if (obs_d is None or pred_wet is None) else abs(obs_d - pred_wet),
                "cal_ae": None if obs_d is None else abs(obs_d - pred_cal),
            })
        if ctrl_days and skip_days and np.mean(skip_days) > np.mean(ctrl_days):
            has_contrast = True
        result["wet_night_accuracy"] = {
            "plots": plot_eval,
            "wet_exact": wet_exact,
            "cal_exact": cal_exact,
            "has_dry_wet_contrast": has_contrast,
            "ctrl_days": ctrl_days,
            "skip_days": skip_days,
        }
        result["totals"] = {
            "harvested_plots": len(harvested_tiles),
            "harvested_qty": total_harvested_qty,
            "shipped_qty": total_shipped_qty,
            "payout_g": total_payout_g,
            "all_e_d_zero": all(r["e_d"] == 0 for r in result["ledger_reconcile"]),
            "ledger_events": len(ledger.export_events()),
            "bin_end_empty": len(ledger.bin_balance()) == 0,
        }
        (root_folder / "ledger_events.json").write_text(json.dumps(ledger.export_events(), indent=2), encoding="utf-8")

        reload_ok = (not do_crop_reload) or bool(result["crop_reload"] and result["crop_reload"]["ok"])
        result["ok"] = (
            len(harvested_tiles) == 4
            and total_shipped_qty == total_harvested_qty
            and result["totals"]["all_e_d_zero"]
            and result["totals"]["bin_end_empty"]
            and wet_exact == 4
            and reload_ok
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}:{exc}"
        print(f"[{run_id}] ERROR: {result['error']}", flush=True)
    finally:
        (root_folder / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--stage", choices=["pilot", "validation", "confirm"], required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    validate_save_folder_name(args.session)
    session_dir = RUNS / args.session

    if args.stage == "confirm":
        if not args.manifest or not args.manifest.exists():
            parser.error("--stage confirm requires --manifest frozen.json")
        frozen = json.loads(args.manifest.read_text(encoding="utf-8"))
        if frozen.get("code_hashes") != _code_hashes():
            raise RuntimeError("Frozen code hash mismatch!")
        if session_dir.exists():
            raise RuntimeError(f"Confirm session ID already occupied: {session_dir}")
        session_dir.mkdir(parents=True, exist_ok=False)
        results = []
        for idx, spec in enumerate(frozen["roots"], 1):
            r = run_d14_root(
                session_dir / spec["root_id"],
                run_id=spec["root_id"],
                seed=int(spec["seed"]),
                do_crop_reload=bool(spec["crop_reload"]),
                do_immature_control=False,
                do_hold_in_bag_control=False,
                farmer_name=f"D14c{idx}",
            )
            results.append(r)
        (session_dir / "summary.json").write_text(json.dumps({"session": args.session, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        ok_n = sum(1 for r in results if r["ok"])
        print(f"[D14 confirm] DONE {ok_n}/{len(results)} roots passed", flush=True)
        sys.exit(0 if ok_n >= 7 else 1)

    if session_dir.exists():
        raise RuntimeError(f"Session ID already occupied: {session_dir}")
    session_dir.mkdir(parents=True, exist_ok=False)

    if args.stage == "pilot":
        r = run_d14_root(
            session_dir / "root_1",
            run_id=f"{args.session}_r1",
            seed=161401,
            do_crop_reload=True,
            do_immature_control=True,
            do_hold_in_bag_control=False,
            farmer_name="D14p",
        )
        (session_dir / "summary.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if r["ok"] else 1)

    if args.stage == "validation":
        r1 = run_d14_root(
            session_dir / "val_1",
            run_id=f"{args.session}_v1",
            seed=1614021,
            do_crop_reload=True,
            do_immature_control=True,
            do_hold_in_bag_control=True,
            farmer_name="D14v1",
        )
        r2 = run_d14_root(
            session_dir / "val_2",
            run_id=f"{args.session}_v2",
            seed=1614022,
            do_crop_reload=False,
            do_immature_control=False,
            do_hold_in_bag_control=False,
            farmer_name="D14v2",
        )
        frozen = {
            "package": "D14",
            "version": "v1",
            "source_validation": args.session,
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(),
            "code_hashes": _code_hashes(),
            "roots": [
                {"root_id": f"D14c_{i}", "seed": 1614030 + i, "crop_reload": i in (2, 4, 6, 8)}
                for i in range(1, 9)
            ],
        }
        (session_dir / "summary.json").write_text(json.dumps({"v1": r1, "v2": r2}, indent=2, ensure_ascii=False), encoding="utf-8")
        (session_dir / "frozen.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[D14 validation] v1={r1['ok']} v2={r2['ok']}", flush=True)
        sys.exit(0 if (r1["ok"] and r2["ok"]) else 1)


if __name__ == "__main__":
    main()

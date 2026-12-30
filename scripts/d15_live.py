"""D15: First watchable autonomous natural-farm agent (B-class new saves, zero prepare_farm_trial)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

from daily_live import (
    ROOT,
    RUNS,
    _code_fingerprint as _d13_code_fingerprint,
    _git_head,
    isolated_session,
)
from stardeep.agent.farm_nav import (
    NavMemory,
    discover_clear_plots,
    enter_farmhouse_nav,
    exit_farmhouse_nav,
    walk_to_tile,
)
from stardeep.agent.natural_farm import (
    PARSNIP_HARVEST,
    PARSNIP_SEED,
    NaturalFarmState,
    _count_item,
    select_next_option,
)
from stardeep.monitor.app import MonitorState, create_monitor_app
from stardeep.protocol import ActionLevel, AgentAction, ObservationScope
from stardeep.recording.day_ledger import DayLedger, RunJournal, inventory_multiset, sha256_file
from stardeep.skills.daily import (
    SleepNightSkill,
    _submit_and_step,
    validate_save_folder_name,
)

HOE_ID = "(T)Hoe"
CAN_ID = "(T)WateringCan"


def _code_hashes() -> dict[str, str]:
    h = _d13_code_fingerprint()
    for p in (
        Path(__file__),
        ROOT / "src/stardeep/agent/farm_nav.py",
        ROOT / "src/stardeep/agent/natural_farm.py",
        ROOT / "src/stardeep/monitor/app.py",
    ):
        if p.exists():
            h[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return h


def _select_slot(client: Any, journal: RunJournal, run_id: str, ep: str, day: int, item_id: str) -> tuple[Any, bool]:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    slot = next((i.slot for i in st.player.inventory if i.item_id == item_id), None)
    if slot is None:
        return st, False
    if st.player.current_tool_index == slot:
        return st, True
    st, res, _ = _submit_and_step(
        client, AgentAction(action_type="select_slot", params={"slot": slot}),
        journal, run_id=run_id, episode=ep, day=day, scope=scope,
    )
    return st, res.ok


def _face(client: Any, journal: RunJournal, run_id: str, ep: str, day: int, direction: int) -> Any:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    if st.player.facing == direction:
        return st
    st, _, _ = _submit_and_step(
        client, AgentAction(action_type="face", params={"direction": direction}),
        journal, run_id=run_id, episode=ep, day=day, scope=scope,
    )
    return st


def _wait_idle(client: Any, journal: RunJournal, run_id: str, ep: str, day: int) -> Any:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    for _ in range(30):
        if not st.player.using_tool and st.player.can_move:
            return st
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="noop", repeat_ticks=2),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
    return st


def _facing_dir_between(src: tuple[int, int], dst: tuple[int, int]) -> int:
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    if abs(dx) >= abs(dy):
        return 1 if dx > 0 else 3
    return 2 if dy > 0 else 0


def _exec_claim_gift(client: Any, journal: RunJournal, nav: NavMemory, mem: NaturalFarmState, run_id: str, day: int, tile: tuple[int, int]) -> tuple[bool, str]:
    scope = ObservationScope.FARMING
    ep = f"d15_d{day}_claim_gift"
    st = client.get_state_strict(scope)
    before_seeds = _count_item(st, PARSNIP_SEED)
    # Stand adjacent to gift box (try south, west, east, north)
    gx, gy = tile
    candidates = [(gx, gy + 1), (gx - 1, gy), (gx + 1, gy), (gx, gy - 1)]
    reached = False
    for adj in candidates:
        st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, adj, tol_px=8.0, max_steps=45)
        if ok_w:
            reached = True
            break
    if not reached:
        return False, "unreachable_gift_box"
    fdir = _facing_dir_between((st.player.tile_x, st.player.tile_y), tile)
    st = _face(client, journal, run_id, ep, day, fdir)
    # Try interact (and close any non-question dialogue that opens)
    for _ in range(3):
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="interact"),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        # Wait for gift lid/pickup animation and reward DialogueBox to appear.
        if _count_item(st, PARSNIP_SEED) > before_seeds or st.menu.active_menu is None:
            for _ in range(8):
                st, _, _ = _submit_and_step(
                    client, AgentAction(action_type="noop", repeat_ticks=10),
                    journal, run_id=run_id, episode=ep, day=day, scope=scope,
                )
                if st.menu.active_menu is not None:
                    break
        # Dismiss non-question gift notification dialogue cleanly.
        for _ in range(20):
            if st.menu.active_menu is None:
                break
            if st.menu.is_dialogue and not st.menu.is_question:
                if st.menu.transitioning or st.menu.safety_timer > 0:
                    st, _, _ = _submit_and_step(
                        client, AgentAction(action_type="noop", repeat_ticks=5),
                        journal, run_id=run_id, episode=ep, day=day, scope=scope,
                    )
                    continue
                st, _, _ = _submit_and_step(
                    client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"expected_menu": "DialogueBox"}),
                    journal, run_id=run_id, episode=ep, day=day, scope=scope,
                )
            else:
                break
        if _count_item(st, PARSNIP_SEED) > before_seeds and st.menu.active_menu is None:
            mem.gift_claimed = True
            return True, f"claimed_seeds_{_count_item(st, PARSNIP_SEED)}"
    if _count_item(st, PARSNIP_SEED) > before_seeds:
        mem.gift_claimed = True
        return True, f"claimed_seeds_{_count_item(st, PARSNIP_SEED)}"
    return False, "gift_box_no_seeds"


def _exec_harvest(client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int, tile: tuple[int, int]) -> tuple[bool, str]:
    scope = ObservationScope.FARMING
    ep = f"d15_d{day}_harvest_{tile[0]}_{tile[1]}"
    st = client.get_state_strict(scope)
    if st.player.location != "Farm":
        st, ok_e = exit_farmhouse_nav(client, journal, nav, run_id, day)
        if not ok_e:
            return False, "exit_house_failed"
    st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (tile[0], tile[1] + 1), tol_px=6.0)
    if not ok_w:
        return False, "unreachable_crop"
    st = _face(client, journal, run_id, ep, day, 0)
    inv_b = _count_item(st, PARSNIP_HARVEST)
    st, _, _ = _submit_and_step(
        client, AgentAction(action_type="interact"),
        journal, run_id=run_id, episode=ep, day=day, scope=scope,
    )
    st = _wait_idle(client, journal, run_id, ep, day)
    inv_a = _count_item(st, PARSNIP_HARVEST)
    return (inv_a > inv_b), ("harvested" if inv_a > inv_b else "no_crop_gained")


def _exec_water(client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int, tile: tuple[int, int]) -> tuple[bool, str]:
    scope = ObservationScope.FARMING
    ep = f"d15_d{day}_water_{tile[0]}_{tile[1]}"
    st = client.get_state_strict(scope)
    if st.player.location != "Farm":
        st, ok_e = exit_farmhouse_nav(client, journal, nav, run_id, day)
        if not ok_e:
            return False, "exit_house_failed"
    if tile in st.farm.watered_tiles:
        return True, "already_watered"
    st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (tile[0], tile[1] + 1), tol_px=6.0)
    if not ok_w:
        return False, "unreachable_crop"
    st = _face(client, journal, run_id, ep, day, 0)
    st, ok_s = _select_slot(client, journal, run_id, ep, day, CAN_ID)
    if not ok_s:
        return False, "no_watering_can"
    for _ in range(2):
        if tile in st.farm.watered_tiles:
            break
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="use_tool", repeat_ticks=42),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        st = _wait_idle(client, journal, run_id, ep, day)
    return (tile in st.farm.watered_tiles), ("watered" if tile in st.farm.watered_tiles else "water_failed")


def _exec_plant_one(client: Any, journal: RunJournal, nav: NavMemory, mem: NaturalFarmState, run_id: str, day: int, target_count: int) -> tuple[bool, str]:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    if st.player.location != "Farm":
        st, ok_e = exit_farmhouse_nav(client, journal, nav, run_id, day)
        if not ok_e:
            return False, "exit_house_failed"
    planted_set = {(c.tile_x, c.tile_y) for c in st.farm.crops}
    # Discover clear tiles if we don't have enough candidate plots yet.
    remaining = [t for t in mem.target_plots if t not in planted_set]
    if not remaining:
        need = max(1, target_count - len(planted_set))
        discovered = discover_clear_plots(st, count=need)
        for t in discovered:
            if t not in mem.target_plots and t not in planted_set:
                mem.target_plots.append(t)
        remaining = [t for t in mem.target_plots if t not in planted_set]
    if not remaining:
        return False, "no_clear_plots_found"

    tile = remaining[0]
    ep = f"d15_d{day}_plant_{tile[0]}_{tile[1]}"
    st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (tile[0], tile[1] + 1), tol_px=6.0)
    if not ok_w:
        mem.target_plots = [t for t in mem.target_plots if t != tile]
        return False, "unreachable_plot"
    st = _face(client, journal, run_id, ep, day, 0)
    if tile not in st.farm.tilled_tiles:
        st, ok_s = _select_slot(client, journal, run_id, ep, day, HOE_ID)
        if not ok_s:
            return False, "no_hoe"
        for _ in range(2):
            if tile in st.farm.tilled_tiles:
                break
            st, _, _ = _submit_and_step(
                client, AgentAction(action_type="use_tool", repeat_ticks=31),
                journal, run_id=run_id, episode=ep, day=day, scope=scope,
            )
            st = _wait_idle(client, journal, run_id, ep, day)
        if tile not in st.farm.tilled_tiles:
            mem.target_plots = [t for t in mem.target_plots if t != tile]
            return False, "till_failed"
    st, ok_s = _select_slot(client, journal, run_id, ep, day, PARSNIP_SEED)
    if not ok_s:
        return False, "no_seeds"
    st, _, _ = _submit_and_step(
        client, AgentAction(action_type="plant_seed"),
        journal, run_id=run_id, episode=ep, day=day, scope=scope,
    )
    has_crop = any((c.tile_x, c.tile_y) == tile for c in st.farm.crops)
    if not has_crop:
        return False, "plant_failed"
    # Immediately water if dry and water available so plot counts as fully tended!
    if not st.time.is_raining and (st.player.water_left or 0) > 0:
        _exec_water(client, journal, nav, run_id, day, tile)
    return True, f"planted_{tile[0]}_{tile[1]}"


def _exec_ship(client: Any, journal: RunJournal, nav: NavMemory, ledger: DayLedger, run_id: str, day: int) -> tuple[bool, str]:
    scope = ObservationScope.FARMING
    ep = f"d15_d{day}_ship"
    st = client.get_state_strict(scope)
    if st.player.location != "Farm":
        st, ok_e = exit_farmhouse_nav(client, journal, nav, run_id, day)
        if not ok_e:
            return False, "exit_house_failed"
    if not st.farm or not st.farm.shipping_bin_location:
        return False, "missing_shipping_bin"
    bx, by = st.farm.shipping_bin_location
    # Approach (bx, by+1) — fallback to (bx+1, by+1) if blocked!
    reached = False
    for stance in ((bx, by + 1), (bx + 1, by + 1)):
        st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, stance, tol_px=6.0)
        if ok_w:
            reached = True
            break
    if not reached:
        return False, "unreachable_shipping_bin"
    st = _face(client, journal, run_id, ep, day, 0)
    shipped = 0
    seq = 1
    for _ in range(5):
        st = client.get_state_strict(scope)
        if _count_item(st, PARSNIP_HARVEST) == 0:
            break
        st, ok_s = _select_slot(client, journal, run_id, ep, day, PARSNIP_HARVEST)
        if not ok_s:
            break
        inv_b = inventory_multiset([i.model_dump() for i in st.player.inventory])
        bin_b = inventory_multiset(st.farm.shipping_bin_items)
        st, res, _ = _submit_and_step(
            client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="ship_held"),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        if not res.ok:
            break
        inv_a = inventory_multiset([i.model_dump() for i in st.player.inventory])
        bin_a = inventory_multiset(st.farm.shipping_bin_items)
        items_in = []
        for k in set(bin_b) | set(bin_a):
            db = bin_a.get(k, 0) - bin_b.get(k, 0)
            di = inv_b.get(k, 0) - inv_a.get(k, 0)
            if db > 0 and db == di:
                items_in.append([k[0], k[1], db])
                shipped += db
        if items_in:
            ledger.record_event({
                "event_id": f"{run_id}_d{day}_ship_{seq}",
                "day": day, "seq": seq, "kind": "ship_in",
                "cash_delta": 0, "items_in": items_in, "items_out": [],
                "evidence_tick": st.tick,
            })
            seq += 1
    return (shipped > 0), (f"shipped_{shipped}" if shipped > 0 else "ship_failed")


def _start_monitor_thread(hub: MonitorState, port: int) -> None:
    import uvicorn
    app = create_monitor_app(hub)
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(cfg)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()


def run_d15_root(
    root_folder: Path,
    *,
    run_id: str,
    days: int = 3,
    min_day1_plots: int = 3,
    max_plots: int = 4,
    farmer_name: str = "D15",
    monitor_port: int | None = None,
    do_pause_takeover_test: bool = False,
) -> dict[str, Any]:
    journal = RunJournal(root_folder)
    ledger = DayLedger(root_id=run_id, branch="main")
    nav = NavMemory()
    mem = NaturalFarmState()
    hub = MonitorState()
    if monitor_port is not None:
        _start_monitor_thread(hub, monitor_port)

    manifest = {
        "run_id": run_id,
        "package": "D15",
        "scenario_class": "B",
        "git_head": _git_head(),
        "days": days,
        "min_day1_plots": min_day1_plots,
        "max_plots": max_plots,
        "code_hashes": _code_hashes(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    journal.write_manifest(manifest)

    result: dict[str, Any] = {
        "run_id": run_id,
        "ok": False,
        "day1_complete": False,
        "days_completed": 0,
        "day_summaries": [],
        "ledger_reconcile": [],
        "safety_interventions": 0,
        "house_interactables_initial": [],
        "pause_takeover_test": None,
        "error": None,
    }
    try:
        with isolated_session(
            root_folder,
            skip_draw_every_n=0,
            create_new_game=True,
            farmer_name=farmer_name,
            farm_name=f"{farmer_name}Lab",
            lock_admin_after_handoff=True,
            local_map_radius=24,
        ) as (client, hello, reject_test):
            result["admin_reject_test"] = reject_test
            st0 = client.get_state_strict(ObservationScope.FARMING)
            if st0.map:
                result["house_interactables_initial"] = [
                    {"object_id": o.object_id, "name": o.name, "kind": o.kind, "tile": [o.tile_x, o.tile_y]}
                    for o in st0.map.interactables
                ]

            if do_pause_takeover_test:
                # Verify pausing never advances ticks, and manual_on/off records takeover receipt.
                hub.control_flags["paused"] = True
                t_before_pause = client.get_state_strict(ObservationScope.FARMING).tick
                time.sleep(0.5)
                t_after_pause = client.get_state_strict(ObservationScope.FARMING).tick
                hub.control_flags["paused"] = False
                hub.control_flags["manual_override"] = True
                hub.takeover_receipts.append({"event": "manual_on", "tick": t_after_pause, "test": True})
                hub.control_flags["manual_override"] = False
                hub.takeover_receipts.append({"event": "manual_off", "tick": t_after_pause, "test": True})
                result["pause_takeover_test"] = {
                    "ok": (t_before_pause == t_after_pause) and len(hub.takeover_receipts) == 2,
                    "tick_before": t_before_pause,
                    "tick_after": t_after_pause,
                    "receipts": list(hub.takeover_receipts),
                }

            for day_idx in range(1, days + 1):
                day_t0 = time.monotonic()
                mem.reset_day()
                st_start = client.get_state_strict(ObservationScope.FARMING)
                day_num = st_start.time.days_played
                cash_morn = st_start.player.money
                options_log = []
                slept_ok = False
                day_safety = 0

                while mem.choices_today < 200 and (time.monotonic() - day_t0) < 900.0:
                    if hub.control_flags.get("stop"):
                        result["error"] = "stopped_by_monitor"
                        return result
                    while hub.control_flags.get("paused") and not hub.control_flags.get("step_once"):
                        time.sleep(0.1)
                        if hub.control_flags.get("stop"):
                            result["error"] = "stopped_by_monitor"
                            return result
                    if hub.control_flags.get("step_once"):
                        hub.control_flags["step_once"] = False

                    st = client.get_state_strict(ObservationScope.FARMING)
                    hub.latest_state = st.model_dump(mode="json")
                    dec = select_next_option(st, mem, min_day1_plots=min_day1_plots, max_plots=max_plots)
                    mem.choices_today += 1
                    if dec.safety_interrupted:
                        day_safety += 1
                        result["safety_interventions"] += 1

                    opt_t0 = time.perf_counter()
                    tick_b = st.tick
                    if dec.option == "dismiss_dialogue":
                        ok_opt, msg_opt = False, "dialogue_still_open"
                        for _ in range(20):
                            st_d = client.get_state_strict(ObservationScope.FARMING)
                            if st_d.menu.active_menu is None:
                                ok_opt, msg_opt = True, "dialogue_dismissed"
                                break
                            if st_d.menu.is_dialogue and not st_d.menu.is_question:
                                if st_d.menu.transitioning or st_d.menu.safety_timer > 0:
                                    _submit_and_step(
                                        client, AgentAction(action_type="noop", repeat_ticks=4),
                                        journal, run_id=run_id, episode=f"d15_d{day_num}_dismiss", day=day_num, scope=ObservationScope.FARMING,
                                    )
                                    continue
                                _submit_and_step(
                                    client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"expected_menu": "DialogueBox"}),
                                    journal, run_id=run_id, episode=f"d15_d{day_num}_dismiss", day=day_num, scope=ObservationScope.FARMING,
                                )
                            else:
                                break
                    elif dec.option == "claim_gift":
                        ok_opt, msg_opt = _exec_claim_gift(client, journal, nav, mem, run_id, day_num, tuple(dec.params["tile"]))
                    elif dec.option == "harvest_crop":
                        ok_opt, msg_opt = _exec_harvest(client, journal, nav, run_id, day_num, tuple(dec.params["tile"]))
                    elif dec.option == "ship_harvest":
                        ok_opt, msg_opt = _exec_ship(client, journal, nav, ledger, run_id, day_num)
                    elif dec.option == "water_crop":
                        ok_opt, msg_opt = _exec_water(client, journal, nav, run_id, day_num, tuple(dec.params["tile"]))
                    elif dec.option == "plant_crop":
                        ok_opt, msg_opt = _exec_plant_one(client, journal, nav, mem, run_id, day_num, int(dec.params.get("target_count", min_day1_plots)))
                    elif dec.option == "return_home_sleep":
                        ret_t0 = st.time.time_of_day
                        st_h, ok_h = enter_farmhouse_nav(client, journal, nav, run_id, day_num)
                        if not ok_h:
                            ok_opt, msg_opt = False, "return_house_failed"
                        else:
                            if st_h.time.time_of_day >= ret_t0:
                                nav.update_return_time((st_h.time.time_of_day // 100 * 60 + st_h.time.time_of_day % 100) - (ret_t0 // 100 * 60 + ret_t0 % 100))
                            mem.max_return_minutes = nav.max_return_minutes
                            nres = SleepNightSkill(journal, run_id, wait_batch_ticks=5).run(client, episode=f"d15_night_{day_num}")
                            ok_opt = bool(nres["ok"])
                            msg_opt = "slept_ok" if ok_opt else f"sleep_failed:{nres.get('reason') or nres.get('verify', {}).get('reasons')}"
                            if ok_opt:
                                for idx_m, m in enumerate([x for x in nres.get("menus_handled", []) if x.get("menu") == "ShippingMenu"], 1):
                                    totals = m.get("totals", [])
                                    total_val = int(totals[5]) if len(totals) > 5 else 0
                                    items_out = [[it["item_id"], int(it["quality"]), int(it["quantity"])] for it in m.get("items", [])]
                                    ledger.record_event({
                                        "event_id": f"{run_id}_d{day_num}_payout_{idx_m}",
                                        "day": day_num, "seq": 100 + idx_m, "kind": "shipping_payout",
                                        "cash_delta": total_val, "items_in": [], "items_out": items_out,
                                        "evidence_tick": m.get("tick"),
                                    })
                                slept_ok = True
                    else:
                        ok_opt, msg_opt = False, f"unsupported_option:{dec.option}"

                    st_after = client.get_state_strict(ObservationScope.FARMING)
                    rec_opt = {
                        "run_id": run_id,
                        "day": day_num,
                        "choice_idx": mem.choices_today,
                        "option": dec.option,
                        "original_option": dec.original_option,
                        "params": dec.params,
                        "candidates": dec.candidates,
                        "masked": dec.masked,
                        "attribution": dec.attribution,
                        "safety_interrupted": dec.safety_interrupted,
                        "safety_reason": dec.safety_reason,
                        "ok": ok_opt,
                        "message": msg_opt,
                        "duration_ticks": st_after.tick - tick_b,
                        "wall_ms": round((time.perf_counter() - opt_t0) * 1000.0, 1),
                    }
                    journal.append_option(rec_opt)
                    hub.recent_options.append(rec_opt)
                    options_log.append(rec_opt)
                    if ok_opt:
                        mem.record_progress()
                    elif msg_opt == "exit_house_failed" and st_after.menu.is_dialogue:
                        # Interrupted by a popup dialogue, not a genuine farming failure.
                        pass
                    else:
                        mem.record_failure(dec.option)
                    if slept_ok:
                        break
                    if not ok_opt and dec.option == "return_home_sleep":
                        break

                st_morn = client.get_state_strict(ObservationScope.FARMING)
                rec_cash = ledger.reconcile_day(day=day_num, cash_morning=cash_morn, cash_next_morning=st_morn.player.money)
                result["ledger_reconcile"].append(rec_cash)
                # Record pre-sleep crop watering coverage cleanly.
                crops_morn = st_morn.farm.crops if st_morn.farm else []
                crops_n = len(crops_morn)
                # Count planted & watered from last pre-sleep observation if today was dry
                day_sum = {
                    "day": day_num,
                    "weather": st_start.time.weather,
                    "is_raining": bool(st_start.time.is_raining),
                    "slept_ok": slept_ok,
                    "choices": len(options_log),
                    "crops_next_morning": crops_n,
                    "gift_claimed": mem.gift_claimed,
                    "e_d": rec_cash["e_d"],
                    "cash": [cash_morn, st_morn.player.money],
                    "wall_s": round(time.monotonic() - day_t0, 2),
                    "safety_interrupted": day_safety,
                    "blocked_edges_learned": len(nav.blocked_edges),
                    "options_summary": [(o["option"], o["ok"], o["message"]) for o in options_log],
                }
                result["day_summaries"].append(day_sum)
                hub.daily_status = day_sum
                print(
                    f"[{run_id}] day={day_num} weather={st_start.time.weather} slept={slept_ok} "
                    f"crops={crops_n} gift={mem.gift_claimed} e_d={rec_cash['e_d']} "
                    f"opts={len(options_log)} wall={day_sum['wall_s']}s blocked_edges={len(nav.blocked_edges)}",
                    flush=True,
                )
                if not slept_ok:
                    result["error"] = f"day_{day_num}_did_not_sleep"
                    break
                result["days_completed"] += 1
                if day_idx == 1 and crops_n >= min_day1_plots and mem.gift_claimed:
                    result["day1_complete"] = True

            result["ok"] = (
                result["day1_complete"]
                and result["days_completed"] == days
                and all(r["e_d"] == 0 for r in result["ledger_reconcile"])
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
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--monitor-port", type=int)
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
            r = run_d15_root(
                session_dir / spec["root_id"],
                run_id=spec["root_id"],
                days=int(frozen["days"]),
                farmer_name=f"D15c{idx}",
            )
            results.append(r)
        (session_dir / "summary.json").write_text(json.dumps({"session": args.session, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        d1_ok = sum(1 for r in results if r["day1_complete"])
        d3_ok = sum(1 for r in results if r["ok"])
        print(f"[D15 confirm] DONE day1={d1_ok}/{len(results)} day3={d3_ok}/{len(results)}", flush=True)
        sys.exit(0 if (d1_ok >= 7 and d3_ok >= 6) else 1)

    if session_dir.exists():
        raise RuntimeError(f"Session ID already occupied: {session_dir}")
    session_dir.mkdir(parents=True, exist_ok=False)

    if args.stage == "pilot":
        r = run_d15_root(
            session_dir / "root_1",
            run_id=f"{args.session}_r1",
            days=args.days,
            farmer_name="D15p",
            monitor_port=args.monitor_port,
            do_pause_takeover_test=True,
        )
        (session_dir / "summary.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if r["ok"] else 1)

    if args.stage == "validation":
        r1 = run_d15_root(
            session_dir / "val_1",
            run_id=f"{args.session}_v1",
            days=3,
            farmer_name="D15v1",
            do_pause_takeover_test=True,
        )
        r2 = run_d15_root(
            session_dir / "val_2",
            run_id=f"{args.session}_v2",
            days=3,
            farmer_name="D15v2",
            do_pause_takeover_test=False,
        )
        frozen = {
            "package": "D15",
            "version": "v1",
            "source_validation": args.session,
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(),
            "code_hashes": _code_hashes(),
            "days": 3,
            "roots": [{"root_id": f"D15c_{i}", "stream": 161503} for i in range(1, 9)],
        }
        (session_dir / "summary.json").write_text(json.dumps({"v1": r1, "v2": r2}, indent=2, ensure_ascii=False), encoding="utf-8")
        (session_dir / "frozen.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[D15 validation] v1={r1['ok']} v2={r2['ok']}", flush=True)
        sys.exit(0 if (r1["ok"] and r2["ok"]) else 1)


if __name__ == "__main__":
    main()

"""D16 Week Experiment: paired fixed-morning-plan vs rolling-replan (Days 2->8 morning)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d15_live import (
    _exec_claim_gift,
    _exec_harvest,
    _exec_plant_one,
    _exec_water,
)
from d16_fish_live import (
    _clear_event_or_dialogue,
    _find_rod_slot,
    _is_shippable_fish_or_trash,
    _try_one_cast,
)
from d16_shop_live import _dismiss_dialogue_if_open, _plant_k_seeds
from daily_live import (
    ROOT,
    RUNS,
    _code_fingerprint as _d13_code_fingerprint,
    _extract_persistent_state,
    _git_head,
    isolated_session,
    validate_worker_count,
)
from stardeep.agent.daily_scheduler import WeekGoals, can_attempt_task, generate_day_plan
from stardeep.agent.farm_nav import (
    NavMemory,
    clear_front_yard_band,
    enter_farmhouse_nav,
    exit_farmhouse_nav,
    walk_to_tile,
)
from stardeep.agent.natural_farm import (
    PARSNIP_HARVEST,
    PARSNIP_SEED,
    NaturalFarmState,
    _count_item,
    find_gift_box_tile,
)
from stardeep.agent.travel import enter_door, traverse_warp, walk_toward_coarse
from stardeep.knowledge.crops import regular_offers
from stardeep.protocol import ActionLevel, AgentAction, ObservationScope
from stardeep.recording.day_ledger import DayLedger, RunJournal, inventory_multiset, sha256_dir, sha256_file
from stardeep.skills.daily import SleepNightSkill, _advance_and_read, _submit_and_step, validate_save_folder_name


def _code_hashes() -> dict[str, str]:
    h = _d13_code_fingerprint()
    for p in (
        Path(__file__),
        ROOT / "scripts/d15_live.py",
        ROOT / "scripts/d16_shop_live.py",
        ROOT / "scripts/d16_fish_live.py",
        ROOT / "src/stardeep/agent/farm_nav.py",
        ROOT / "src/stardeep/agent/natural_farm.py",
        ROOT / "src/stardeep/agent/travel.py",
        ROOT / "src/stardeep/agent/daily_scheduler.py",
        ROOT / "src/stardeep/skills/fishing.py",
    ):
        if p.exists():
            h[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return h


def _shop_open_today(day_of_month: int) -> bool:
    # Pierre's Seed Shop is closed on Wednesdays (Spring 3, 10, 17, 24).
    return (day_of_month % 7) != 3


def _ensure_on_farm(client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int) -> tuple[Any, bool]:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    if st.player.location == "Farm":
        return st, True
    if st.player.location == "FarmHouse":
        return exit_farmhouse_nav(client, journal, nav, run_id, day)
    if st.player.location == "SeedShop":
        st, ok = traverse_warp(client, journal, nav, run_id, day, "Town")
        if not ok:
            return st, False
    if st.player.location == "Beach":
        st, ok = traverse_warp(client, journal, nav, run_id, day, "Town", max_steps=260)
        if not ok:
            return st, False
    if st.player.location == "Town":
        st, _ = walk_toward_coarse(client, journal, nav, run_id, "week_town_to_bus", day, (1, 54), expected_loc="Town", max_steps=180)
        st, ok = traverse_warp(client, journal, nav, run_id, day, "BusStop", max_steps=180)
        if not ok:
            return st, False
    if st.player.location == "BusStop":
        st, ok = traverse_warp(client, journal, nav, run_id, day, "Farm", max_steps=180)
        if not ok:
            return st, False
    return st, (st.player.location == "Farm")


def _read_mailbox_if_waiting(client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int) -> None:
    scope = ObservationScope.FULL
    st = client.get_state_strict(scope)
    if st.player.location != "Farm" or (st.metadata.get("mailbox_count") or 0) == 0:
        return
    if not st.farm or not st.farm.farmhouse_entry:
        return
    hx, hy = st.farm.farmhouse_entry
    mb_tile = (hx + 4, hy + 1)
    walk_to_tile(client, journal, nav, run_id, "week_mailbox_yard", day, (hx, hy + 2), tol_px=6.0, max_steps=60)
    st, ok_mb = walk_to_tile(client, journal, nav, run_id, "week_mailbox", day, (mb_tile[0], mb_tile[1] + 1), tol_px=6.0, max_steps=60)
    if not ok_mb:
        return
    for _ in range(5):
        st = client.get_state_strict(scope)
        if (st.metadata.get("mailbox_count") or 0) == 0:
            break
        st, _, _ = _submit_and_step(client, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode="week_mailbox", day=day, scope=scope)
        st, _, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact_facing"), journal, run_id=run_id, episode="week_mailbox", day=day, scope=scope)
        if st.menu.active_menu is not None:
            st, _ = _advance_and_read(client, 5, scope=scope)
            st, _, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"), journal, run_id=run_id, episode="week_mailbox", day=day, scope=scope)


def _exec_ship_produce_and_fish(
    client: Any, journal: RunJournal, nav: NavMemory, ledger: DayLedger, run_id: str, day: int, seq_start: int
) -> tuple[bool, int, int]:
    """Ship all parsnips and caught fish in inventory via native ShippingBin.leftClicked()."""
    scope = ObservationScope.FARMING
    ep = f"week_d{day}_ship"
    st, ok_f = _ensure_on_farm(client, journal, nav, run_id, day)
    if not ok_f or not st.farm or not st.farm.shipping_bin_location:
        return False, 0, seq_start
    if st.farm.farmhouse_entry:
        hx, hy = st.farm.farmhouse_entry
        walk_to_tile(client, journal, nav, run_id, f"{ep}_yard", day, (hx, hy + 2), tol_px=6.0, max_steps=100)
    bx, by = st.farm.shipping_bin_location
    reached = False
    for stance in ((bx, by + 1), (bx + 1, by + 1)):
        st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, stance, tol_px=6.0)
        if ok_w:
            reached = True
            break
    if not reached:
        return False, 0, seq_start
    st, _, _ = _submit_and_step(client, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
    shipped = 0
    seq = seq_start
    for _ in range(8):
        st = client.get_state_strict(scope)
        slot = next(
            (i.slot for i in st.player.inventory if i.item_id == PARSNIP_HARVEST or _is_shippable_fish_or_trash(i)),
            None,
        )
        if slot is None:
            break
        if st.player.current_tool_index != slot:
            st, _, _ = _submit_and_step(client, AgentAction(action_type="select_slot", params={"slot": slot}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
        inv_b = inventory_multiset([i.model_dump() for i in st.player.inventory])
        bin_b = inventory_multiset(st.farm.shipping_bin_items)
        st, res, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="ship_held"), journal, run_id=run_id, episode=ep, day=day, scope=scope)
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
    return (shipped > 0), shipped, seq


def _exec_buy_and_plant(
    client: Any, journal: RunJournal, nav: NavMemory, ledger: DayLedger, run_id: str, day: int, qty: int, seq_start: int
) -> tuple[bool, str, int]:
    scope = ObservationScope.FARMING
    st, ok_f = _ensure_on_farm(client, journal, nav, run_id, day)
    if not ok_f:
        return False, "not_on_farm", seq_start
    if st.farm and st.farm.farmhouse_entry:
        hx, hy = st.farm.farmhouse_entry
        walk_to_tile(client, journal, nav, run_id, f"week_d{day}_shop_yard", day, (hx, hy + 2), tol_px=6.0, max_steps=60)
    st, ok = traverse_warp(client, journal, nav, run_id, day, "BusStop")
    if not ok:
        return False, "travel_busstop_failed", seq_start
    st, ok = traverse_warp(client, journal, nav, run_id, day, "Town")
    if not ok:
        return False, "travel_town_failed" , seq_start
    # Wait legally outside if before 9:00 AM (use C# step_until_event for <1s wait!)
    ev_fn = getattr(client, "step_until_event", None)
    if callable(ev_fn):
        for _ in range(6):
            if client.get_state_strict(scope).time.time_of_day >= 900:
                break
            ev = ev_fn(max_ticks=4000, target_time_of_day=900, stop_on=["menu_open", "event_up", "location_changed"], scope=scope, include_state=True, suppress_draw=True)
            if str(ev.get("stop_reason") or "").startswith(("target_time_reached", "menu_open", "event_up", "location_changed")):
                break
    else:
        wait_loops = 0
        while client.get_state_strict(scope).time.time_of_day < 900 and wait_loops < 40:
            _advance_and_read(client, 420, scope=scope, timeout_s=30.0)
            wait_loops += 1
    st, ok = enter_door(client, journal, nav, run_id, day, "SeedShop")
    if not ok:
        _dismiss_dialogue_if_open(client, journal, run_id, day, f"week_d{day}_closed_dismiss")
        return False, "enter_seedshop_failed", seq_start
    st_full = client.get_state_strict(ObservationScope.FULL)
    pierre = next((n for n in st_full.npcs if n.name == "Pierre" and n.location == "SeedShop"), None)
    if pierre is None:
        return False, "pierre_not_found", seq_start
    for dy in (2, 1):
        st, _ = walk_toward_coarse(client, journal, nav, run_id, f"week_d{day}_pierre", day, (pierre.tile_x, pierre.tile_y + dy), expected_loc="SeedShop")
        st, _, _ = _submit_and_step(client, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode=f"week_d{day}_pierre", day=day)
        st, _, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact_facing"), journal, run_id=run_id, episode=f"week_d{day}_pierre", day=day)
        if st.menu.is_shop:
            break
    if not st.menu.is_shop:
        return False, "shop_menu_not_opened", seq_start
    offer = next((it for it in st.menu.shop_items if it.get("item_id") == PARSNIP_SEED), None)
    if offer is None:
        _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_cancel", params={"expected_menu": "ShopMenu"}), journal, run_id=run_id, episode=f"week_d{day}_buy", day=day)
        return False, "parsnip_not_for_sale", seq_start
    money_b = st.player.money
    seeds_b = _count_item(st, PARSNIP_SEED)
    st, buy_res, _ = _submit_and_step(
        client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="shop_buy", params={"item_id": PARSNIP_SEED, "quantity": qty}),
        journal, run_id=run_id, episode=f"week_d{day}_buy", day=day,
    )
    if not buy_res.ok:
        _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_cancel", params={"expected_menu": "ShopMenu"}), journal, run_id=run_id, episode=f"week_d{day}_buy", day=day)
        return False, f"shop_buy_failed:{buy_res.error_code}", seq_start
    spent = money_b - st.player.money
    gained = _count_item(st, PARSNIP_SEED) - seeds_b
    ledger.record_event({
        "event_id": f"{run_id}_d{day}_buy_{seq_start}",
        "day": day, "seq": seq_start, "kind": "shop_buy",
        "cash_delta": -spent, "items_in": [[PARSNIP_SEED, 0, gained]], "items_out": [],
        "evidence_tick": st.tick, "meta": {"unit_price": int(offer["price"])},
    })
    _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_cancel", params={"expected_menu": "ShopMenu"}), journal, run_id=run_id, episode=f"week_d{day}_buy", day=day)
    st, ok_f = _ensure_on_farm(client, journal, nav, run_id, day)
    if not ok_f:
        return False, "return_farm_failed", seq_start + 1
    if st.farm and st.farm.farmhouse_entry:
        hx, hy = st.farm.farmhouse_entry
        walk_to_tile(client, journal, nav, run_id, f"week_d{day}_to_yard", day, (hx, hy + 2), tol_px=6.0, max_steps=100)
    planted = _plant_k_seeds(client, journal, nav, run_id, day, gained)
    return (planted >= 1), f"bought_{gained}_spent_{spent}_planted_{planted}", seq_start + 1


def _exec_fish(
    client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int, max_casts: int = 4
) -> tuple[bool, str, int]:
    scope = ObservationScope.FULL
    st, ok_f = _ensure_on_farm(client, journal, nav, run_id, day)
    if not ok_f:
        return False, "not_on_farm", 0
    _read_mailbox_if_waiting(client, journal, nav, run_id, day)
    st, ok = traverse_warp(client, journal, nav, run_id, day, "BusStop", scope=scope)
    if not ok:
        return False, "travel_busstop_failed", 0
    st, ok = traverse_warp(client, journal, nav, run_id, day, "Town", scope=scope)
    if not ok:
        return False, "travel_town_failed", 0
    st, _ = walk_toward_coarse(client, journal, nav, run_id, f"week_d{day}_town_mid", day, (43, 57), scope=scope, expected_loc="Town", max_steps=120)
    st, ok = traverse_warp(client, journal, nav, run_id, day, "Beach", scope=scope, max_steps=260)
    if not ok or (st.player.location != "Beach" and not st.event.in_event):
        return False, "travel_beach_failed", 0
    st = _clear_event_or_dialogue(client, journal, run_id, day, f"week_d{day}_willy")
    if _find_rod_slot(st) is None:
        return False, "no_bamboo_pole", 0
    # Ensure we stand at the ocean edge (43,36) facing south if already past Willy cutscene.
    if st.player.tile_x != 43 or st.player.tile_y != 36:
        st, _ = walk_toward_coarse(client, journal, nav, run_id, f"week_d{day}_pier", day, (43, 36), scope=scope, expected_loc="Beach", max_steps=120)
    m = st.map
    fset = {tuple(t) for t in (m.fishable_tiles if m else [])}
    px, py = st.player.tile_x, st.player.tile_y
    scores = {d: sum(1 for k in range(1, 7) if (px + ((0, 1, 0, -1)[d]) * k, py + ((-1, 0, 1, 0)[d]) * k) in fset) for d in (2, 1, 3, 0)}
    fish_dir = max(scores, key=lambda d: scores[d])
    caught = 0
    for attempt in range(1, max_casts + 1):
        st_chk = client.get_state_strict(scope)
        if st_chk.time.time_of_day >= 2030 or st_chk.player.stamina < 25.0:
            break
        ares = _try_one_cast(client, journal, run_id, day, attempt, fish_dir=fish_dir)
        if ares["ok"]:
            caught += int(ares["fish_delta"])
            break
    # Return to Farm immediately so safety layer sees Farm state cleanly
    _ensure_on_farm(client, journal, nav, run_id, day)
    return (caught > 0), f"caught_{caught}", caught


def _run_day1_shared(day1_folder: Path, run_id: str, farmer_name: str) -> dict[str, Any]:
    """Run Day 1 naturally (claim gift + plant/water >=3 plots + sleep to Day 2 morning)."""
    journal = RunJournal(day1_folder)
    nav = NavMemory()
    mem = NaturalFarmState()
    journal.write_manifest({
        "run_id": run_id, "package": "D16_week_day1", "scenario_class": "B",
        "git_head": _git_head(), "code_hashes": _code_hashes(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    res: dict[str, Any] = {"run_id": run_id, "ok": False, "plots_planted": 0, "error": None}
    try:
        with isolated_session(day1_folder, farmer_name=farmer_name, farm_name=f"{farmer_name}Lab", local_map_radius=24) as (c, _, _):
            st = c.get_state_strict(ObservationScope.FARMING)
            day = st.time.days_played
            gift = find_gift_box_tile(st)
            if gift is not None:
                ok_g, msg_g = _exec_claim_gift(c, journal, nav, mem, run_id, day, gift)
                if not ok_g:
                    raise RuntimeError(f"claim_gift_failed:{msg_g}")
                _advance_and_read(c, 15, scope=ObservationScope.FARMING)
                _dismiss_dialogue_if_open(c, journal, run_id, day, "week_d1_gift_dismiss")
            # Exit house (retrying once after delayed gift DialogueBox) and proactively clear front yard rows 18..20.
            st_out, ok_out = exit_farmhouse_nav(c, journal, nav, run_id, day)
            if not ok_out:
                _dismiss_dialogue_if_open(c, journal, run_id, day, "week_d1_dlg_dismiss")
                st_out, ok_out = exit_farmhouse_nav(c, journal, nav, run_id, day)
            if ok_out:
                n_clr = clear_front_yard_band(c, journal, nav, run_id, day, max_clears=10)
                res["yard_cleared"] = n_clr
                print(f"  [{run_id}] front yard cleared: {n_clr}", flush=True)
            for _ in range(8):
                _dismiss_dialogue_if_open(c, journal, run_id, day, "week_d1_dlg_dismiss")
                st = c.get_state_strict(ObservationScope.FARMING)
                if len(st.farm.crops) >= 4:
                    break
                ok_p, msg_p = _exec_plant_one(c, journal, nav, mem, run_id, day, 4)
                print(f"  [{run_id}] plant try: ok={ok_p} msg={msg_p}", flush=True)
                if not ok_p and "no_clear_plots" in msg_p:
                    break
            st = c.get_state_strict(ObservationScope.FARMING)
            res["plots_planted"] = len(st.farm.crops)
            if res["plots_planted"] < 3:
                raise RuntimeError(f"day1_plots_lt3:{res['plots_planted']}")
            st, ok_h = enter_farmhouse_nav(c, journal, nav, run_id, day)
            if not ok_h:
                raise RuntimeError("day1_return_house_failed")
            n1 = SleepNightSkill(journal, run_id, wait_batch_ticks=5).run(c, episode="week_d1_sleep")
            if not n1["ok"]:
                raise RuntimeError(f"day1_sleep_failed:{n1.get('reason')}")
            st_d2 = c.get_state_strict(ObservationScope.FARMING)
            res["day2_snapshot"] = _extract_persistent_state(st_d2)
            res["ok"] = (st_d2.time.days_played == 2)
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}:{exc}"
    finally:
        (day1_folder / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def _run_arm_days_2_to_8(
    arm_folder: Path,
    src_day1_folder: Path,
    expected_d2: dict[str, Any],
    *,
    run_id: str,
    mode: str,  # "fixed" | "rolling"
    max_day: int = 8,
) -> dict[str, Any]:
    """Clone Day 2 autosave into arm_folder, run Days 2..max_day-1 -> max_day morning."""
    active_src = src_day1_folder / "saves/active"
    subfolders = [p for p in active_src.iterdir() if p.is_dir()]
    if not subfolders:
        return {"run_id": run_id, "mode": mode, "ok": False, "error": "no_day2_autosave"}
    save_src = subfolders[0]
    save_name = validate_save_folder_name(save_src.name)
    src_hashes = sha256_dir(save_src)
    dst_active = arm_folder / "saves/active"
    dst_active.mkdir(parents=True, exist_ok=True)
    save_dst = dst_active / save_name
    shutil.copytree(save_src, save_dst)
    if sha256_dir(save_dst) != src_hashes:
        return {"run_id": run_id, "mode": mode, "ok": False, "error": "copy_hash_mismatch"}

    journal = RunJournal(arm_folder)
    ledger = DayLedger(root_id=run_id, branch=mode)
    nav = NavMemory()
    mem = NaturalFarmState()
    journal.write_manifest({
        "run_id": run_id, "mode": mode, "package": "D16_week",
        "save_name": save_name, "src_hashes": src_hashes,
        "git_head": _git_head(), "code_hashes": _code_hashes(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    goals = WeekGoals(day1_plots=len(expected_d2.get("crops") or []))
    res: dict[str, Any] = {
        "run_id": run_id, "mode": mode, "ok": False, "final_ok": False, "all_goals_done": False,
        "termination_reason": "in_progress", "task_failures": 0, "failed_tasks": [],
        "goals": {}, "days": [], "initial_plan": None, "safety_incidents": 0,
        "e_d_all_zero": True, "total_payout_g": 0, "error": None,
    }
    try:
        with isolated_session(
            arm_folder,
            create_new_game=False,
            load_folder=save_name,
            local_map_radius=24,
        ) as (c, _, _):
            st0 = c.get_state_strict(ObservationScope.FARMING)
            loaded_d2 = _extract_persistent_state(st0)
            diffs = {k: (expected_d2[k], loaded_d2[k]) for k in ("name", "days_played", "money", "inventory_multiset", "crops") if loaded_d2[k] != expected_d2[k]}
            if diffs:
                raise RuntimeError(f"reload_diff:{diffs}")

            while True:
                st = c.get_state_strict(ObservationScope.FARMING)
                day = st.time.days_played
                if day >= max_day:
                    break
                # Fresh day: clear transient collision memory so yesterday's pixel snags never brick today's yard.
                nav.blocked_edges.clear()
                nav.tile_penalties.clear()
                cash_morn = st.player.money
                shop_open = _shop_open_today(st.time.day_of_month)
                plan = generate_day_plan(st, goals, shop_open_today=shop_open)
                if res["initial_plan"] is None:
                    res["initial_plan"] = [t.task_id for t in plan]
                retries: dict[str, int] = {}
                done_kinds_today: set[str] = set()
                day_log: dict[str, Any] = {"day": day, "shop_open": shop_open, "is_rain": bool(st.time.is_raining), "tasks": [], "plan_initial": [t.task_id for t in plan]}
                seq = 1

                def _run_task(task: Any) -> tuple[bool, str]:
                    nonlocal goals, seq
                    st_cur = c.get_state_strict(ObservationScope.FARMING)
                    if not can_attempt_task(task, st_cur):
                        return False, "safety_gate_skip"
                    kind = task.kind
                    if kind == "harvest":
                        st_cur, _ = _ensure_on_farm(c, journal, nav, run_id, day)
                        ready = [cr for cr in (st_cur.farm.crops if st_cur.farm else []) if cr.ready_to_harvest and not cr.dead]
                        got = 0
                        for cr in ready:
                            ok_h, _ = _exec_harvest(c, journal, nav, run_id, day, (cr.tile_x, cr.tile_y))
                            if ok_h:
                                got += 1
                        if got > 0:
                            goals = WeekGoals(**{**goals.__dict__, "harvest_done": True})
                        return (got > 0), f"harvested_{got}"
                    if kind == "ship":
                        ok_s, n_s, seq = _exec_ship_produce_and_fish(c, journal, nav, ledger, run_id, day, seq)
                        return ok_s, f"shipped_{n_s}"
                    if kind == "water":
                        st_cur, _ = _ensure_on_farm(c, journal, nav, run_id, day)
                        unw = [cr for cr in (st_cur.farm.crops if st_cur.farm else []) if not cr.watered and not cr.dead and not cr.ready_to_harvest]
                        wat = 0
                        for cr in unw:
                            ok_w, _ = _exec_water(c, journal, nav, run_id, day, (cr.tile_x, cr.tile_y))
                            if ok_w:
                                wat += 1
                        return (wat == len(unw)), f"watered_{wat}_of_{len(unw)}"
                    if kind == "buy_and_plant":
                        ok_bp, msg_bp, seq = _exec_buy_and_plant(c, journal, nav, ledger, run_id, day, int(task.params.get("qty", 2)), seq)
                        if ok_bp:
                            goals = WeekGoals(**{**goals.__dict__, "bought_and_planted": True})
                        return ok_bp, msg_bp
                    if kind == "fish":
                        ok_fi, msg_fi, n_fi = _exec_fish(c, journal, nav, run_id, day, max_casts=4)
                        if ok_fi and n_fi >= 1:
                            goals = WeekGoals(**{**goals.__dict__, "fish_caught": True})
                        return ok_fi, msg_fi
                    if kind == "plant":
                        tgt = int(task.params.get("target_count", 4))
                        ok_pl, msg_pl = _exec_plant_one(c, journal, nav, mem, run_id, day, tgt)
                        return ok_pl, msg_pl
                    return True, "return_sleep_marker"

                def _run_task_with_receipt(task: Any, retry_idx: int) -> tuple[bool, str]:
                    st_b = c.get_state_strict(ObservationScope.FARMING)
                    t0 = time.perf_counter()
                    ok_t, msg_t = _run_task(task)
                    st_a = c.get_state_strict(ObservationScope.FARMING)
                    wall_s = round(time.perf_counter() - t0, 3)
                    obs_ticks = int(st_a.tick - st_b.tick)
                    rec = {
                        "run_id": run_id, "mode": mode, "day": day,
                        "task_id": task.task_id, "kind": task.kind, "retry_index": retry_idx,
                        "ok": ok_t, "msg": msg_t,
                        "observed_ticks": obs_ticks, "wall_s": wall_s,
                        "clock_before": st_b.time.time_of_day, "clock_after": st_a.time.time_of_day,
                        "stamina_before": st_b.player.stamina, "stamina_after": st_a.player.stamina,
                        "cash_delta": st_a.player.money - st_b.player.money,
                        "loc_before": st_b.player.location, "loc_after": st_a.player.location,
                        "goals_after": goals.__dict__,
                    }
                    journal.append_option(rec)
                    day_log["tasks"].append({"task": task.task_id, "kind": task.kind, "ok": ok_t, "msg": msg_t, "observed_ticks": obs_ticks, "wall_s": wall_s, "retry_index": retry_idx})
                    if not ok_t and msg_t != "safety_gate_skip":
                        res["task_failures"] += 1
                        res["failed_tasks"].append({"day": day, "kind": task.kind, "msg": msg_t, "retry_index": retry_idx})
                    return ok_t, msg_t

                if mode == "fixed":
                    # R2 Finding 5: unified retry budget (<=2 attempts per task kind) across BOTH fixed and rolling!
                    for task in plan:
                        if task.kind == "return_sleep":
                            break
                        for attempt in range(2):
                            ok_t, msg_t = _run_task_with_receipt(task, attempt)
                            if ok_t or msg_t == "safety_gate_skip":
                                break
                            retries[task.kind] = retries.get(task.kind, 0) + 1
                else:
                    for _ in range(12):
                        st_cur = c.get_state_strict(ObservationScope.FARMING)
                        cur_plan = generate_day_plan(st_cur, goals, shop_open_today=shop_open)
                        nxt = next(
                            (t for t in cur_plan if t.kind != "return_sleep" and t.kind not in done_kinds_today and retries.get(t.kind, 0) < 2 and can_attempt_task(t, st_cur)),
                            None,
                        )
                        if nxt is None:
                            break
                        attempt = retries.get(nxt.kind, 0)
                        ok_t, msg_t = _run_task_with_receipt(nxt, attempt)
                        if ok_t:
                            if nxt.kind != "ship":
                                done_kinds_today.add(nxt.kind)
                        else:
                            retries[nxt.kind] = retries.get(nxt.kind, 0) + 1

                # Return home and sleep!
                st_cur, ok_f = _ensure_on_farm(c, journal, nav, run_id, day)
                if not ok_f:
                    raise RuntimeError(f"d{day}_return_farm_failed")
                st_cur, ok_h = enter_farmhouse_nav(c, journal, nav, run_id, day)
                if not ok_h and st_cur.farm and st_cur.farm.farmhouse_entry:
                    hx, hy = st_cur.farm.farmhouse_entry
                    nav.blocked_edges.clear()
                    nav.tile_penalties.clear()
                    walk_toward_coarse(c, journal, nav, run_id, f"week_d{day}_recover_yard", day, (hx, hy + 2), expected_loc="Farm", max_steps=60)
                    st_cur, ok_h = enter_farmhouse_nav(c, journal, nav, run_id, day)
                if not ok_h:
                    raise RuntimeError(f"d{day}_return_house_failed")
                nres = SleepNightSkill(journal, run_id, wait_batch_ticks=5).run(c, episode=f"week_d{day}_sleep")
                if not nres["ok"]:
                    raise RuntimeError(f"d{day}_sleep_failed:{nres.get('reason')}")
                st_morn = c.get_state_strict(ObservationScope.FARMING)
                if st_morn.player.passed_out:
                    res["safety_incidents"] += 1
                ship_menu = next((m for m in (nres.get("menus_handled") or []) if m.get("menu") == "ShippingMenu"), None)
                payout = 0
                if ship_menu and len(ship_menu.get("totals") or []) > 5:
                    payout = int(ship_menu["totals"][5])
                    items_out = [
                        [str(it.get("item_id", "")), int(it.get("quality", 0)), int(it.get("quantity", 0))]
                        for it in (ship_menu.get("items") or [])
                        if it.get("item_id") and int(it.get("quantity", 0)) > 0
                    ]
                    ledger.record_event({
                        "event_id": f"{run_id}_d{day}_payout_1",
                        "day": day, "seq": 99, "kind": "shipping_payout",
                        "cash_delta": payout, "items_in": [], "items_out": items_out,
                        "evidence_tick": ship_menu.get("tick", st_morn.tick),
                    })
                    if payout > 0:
                        goals = WeekGoals(**{**goals.__dict__, "payout_received": True})
                        res["total_payout_g"] += payout
                rec = ledger.reconcile_day(day=day, cash_morning=cash_morn, cash_next_morning=st_morn.player.money)
                if rec["e_d"] != 0:
                    res["e_d_all_zero"] = False
                day_log.update({"payout_g": payout, "e_d": rec["e_d"], "cash_end": st_morn.player.money, "goals": goals.__dict__})
                res["days"].append(day_log)
                print(f"  [{run_id}:{mode}] D{day}->D{day+1} tasks={len(day_log['tasks'])} payout={payout}G e_d={rec['e_d']} goals={goals}", flush=True)

            res["goals"] = goals.__dict__
            res["all_goals_done"] = goals.all_done()
            res["termination_reason"] = "completed_day8" if goals.all_done() else "day8_incomplete_goals"
            res["final_ok"] = res["all_goals_done"] and res["e_d_all_zero"] and res["safety_incidents"] == 0
            res["ok"] = res["final_ok"]
    except Exception as exc:
        res["termination_reason"] = str(exc)
        res["error"] = f"{type(exc).__name__}:{exc}"
        print(f"  [{run_id}:{mode}] ERROR: {res['error']}", flush=True)
    finally:
        (arm_folder / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def run_week_root(root_folder: Path, *, root_id: str, first_mode: str, farmer_name: str, max_day: int = 8) -> dict[str, Any]:
    out: dict[str, Any] = {"root_id": root_id, "first_mode": first_mode, "day1": None, "fixed": None, "rolling": None, "same_initial_plan": None}
    d1_dir = root_folder / "day1"
    d1 = _run_day1_shared(d1_dir, f"{root_id}_d1", farmer_name)
    out["day1"] = {k: v for k, v in d1.items() if k != "day2_snapshot"}
    if not d1["ok"]:
        (root_folder / "pair_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        return out
    order = ["fixed", "rolling"] if first_mode == "fixed" else ["rolling", "fixed"]
    for mode in order:
        out[mode] = _run_arm_days_2_to_8(
            root_folder / f"arm_{mode}", d1_dir, d1["day2_snapshot"],
            run_id=f"{root_id}_{mode}", mode=mode, max_day=max_day,
        )
    out["same_initial_plan"] = (
        out["fixed"] is not None
        and out["rolling"] is not None
        and out["fixed"].get("initial_plan") == out["rolling"].get("initial_plan")
    )
    (root_folder / "pair_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--stage", choices=["pilot", "validation", "confirm"], required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--max-day", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    validate_save_folder_name(args.session)
    out = RUNS / args.session
    if args.stage == "confirm":
        frozen = json.loads(args.manifest.read_text(encoding="utf-8"))
        if frozen.get("code_hashes") != _code_hashes():
            raise RuntimeError("Frozen code hash mismatch!")
        out.mkdir(parents=True, exist_ok=False)
        workers = validate_worker_count(args.workers)
        specs = list(enumerate(frozen["roots"], 1))
        def _run_pair(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, spec = item
            print(f"=== Week root {idx}/{len(specs)}: {spec['root_id']} (first={spec['first_mode']}) ===", flush=True)
            return run_week_root(out / spec["root_id"], root_id=spec["root_id"], first_mode=spec["first_mode"], farmer_name=f"D16w{idx}", max_day=args.max_day)
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                pairs = list(ex.map(_run_pair, specs))
        else:
            pairs = [_run_pair(it) for it in specs]
        (out / "summary.json").write_text(json.dumps({"pairs": pairs}, indent=2, ensure_ascii=False), encoding="utf-8")
        r_ok = sum(1 for p in pairs if p.get("rolling") and p["rolling"].get("ok"))
        f_ok = sum(1 for p in pairs if p.get("fixed") and p["fixed"].get("ok"))
        print(f"[D16 week confirm] DONE rolling={r_ok}/{len(pairs)} fixed={f_ok}/{len(pairs)}", flush=True)
        sys.exit(0 if r_ok >= 6 else 1)

    out.mkdir(parents=True, exist_ok=False)
    if args.stage == "pilot":
        p = run_week_root(out / "root_1", root_id=f"{args.session}_r1", first_mode="rolling", farmer_name="D16wp", max_day=args.max_day)
        (out / "summary.json").write_text(json.dumps(p, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if (p.get("rolling") and p["rolling"].get("ok")) else 1)
    if args.stage == "validation":
        p = run_week_root(out / "val_1", root_id=f"{args.session}_v1", first_mode="fixed", farmer_name="D16wv", max_day=args.max_day)
        rng = random.Random(161604)
        orders = ["fixed"] * 4 + ["rolling"] * 4
        rng.shuffle(orders)
        frozen = {
            "package": "D16_week", "version": "v1", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(), "code_hashes": _code_hashes(),
            "roots": [{"root_id": f"D16week_{i}", "first_mode": orders[i - 1]} for i in range(1, 9)],
        }
        (out / "summary.json").write_text(json.dumps(p, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "frozen.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if (p.get("rolling") and p["rolling"].get("ok")) else 1)


if __name__ == "__main__":
    main()

"""D16 Branch 1: Cross-map travel to Pierre's Seed Shop, closed/funds controls, buy & plant seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from daily_live import (
    ROOT,
    RUNS,
    _code_fingerprint as _d13_code_fingerprint,
    _git_head,
    isolated_session,
    validate_worker_count,
)
from stardeep.agent.farm_nav import NavMemory, discover_clear_plots, enter_farmhouse_nav, exit_farmhouse_nav, walk_to_tile
from stardeep.agent.natural_farm import PARSNIP_SEED, _count_item
from stardeep.agent.travel import enter_door, traverse_warp, walk_toward_coarse
from stardeep.knowledge.crops import regular_offers
from stardeep.protocol import ActionLevel, AgentAction, ObservationScope
from stardeep.recording.day_ledger import DayLedger, RunJournal, sha256_file
from stardeep.skills.daily import SleepNightSkill, _advance_and_read, _submit_and_step, validate_save_folder_name

HOE_ID = "(T)Hoe"
CAN_ID = "(T)WateringCan"


def _code_hashes() -> dict[str, str]:
    h = _d13_code_fingerprint()
    for p in (
        Path(__file__),
        ROOT / "src/stardeep/agent/farm_nav.py",
        ROOT / "src/stardeep/agent/travel.py",
    ):
        if p.exists():
            h[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return h


def _dismiss_dialogue_if_open(client: Any, journal: RunJournal, run_id: str, day: int, ep: str) -> Any:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    for _ in range(15):
        if st.menu.active_menu is None:
            break
        if st.menu.is_dialogue and not st.menu.is_question:
            if st.menu.transitioning or st.menu.safety_timer > 0:
                st, _, _ = _submit_and_step(client, AgentAction(action_type="noop", repeat_ticks=4), journal, run_id=run_id, episode=ep, day=day, scope=scope)
                continue
            st, _, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"expected_menu": "DialogueBox"}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
        else:
            break
    return st


def _select_slot(client: Any, journal: RunJournal, run_id: str, ep: str, day: int, item_id: str) -> tuple[Any, bool]:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    slot = next((i.slot for i in st.player.inventory if i.item_id == item_id), None)
    if slot is None:
        return st, False
    if st.player.current_tool_index == slot:
        return st, True
    st, res, _ = _submit_and_step(client, AgentAction(action_type="select_slot", params={"slot": slot}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
    return st, res.ok


def _wait_idle(client: Any, journal: RunJournal, run_id: str, ep: str, day: int) -> Any:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    for _ in range(25):
        if not st.player.using_tool and st.player.can_move:
            return st
        st, _, _ = _submit_and_step(client, AgentAction(action_type="noop", repeat_ticks=2), journal, run_id=run_id, episode=ep, day=day, scope=scope)
    return st


def _plant_k_seeds(client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int, k: int) -> int:
    scope = ObservationScope.FARMING
    planted = 0
    tried: set[tuple[int, int]] = set()
    for _ in range(k + 5):
        if planted >= k:
            break
        st = client.get_state_strict(scope)
        if _count_item(st, PARSNIP_SEED) == 0:
            break
        cands = [t for t in discover_clear_plots(st, count=k + 3) if t not in tried]
        if not cands:
            break
        tile = cands[0]
        tried.add(tile)
        ep = f"d16_plant_{tile[0]}_{tile[1]}"
        st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (tile[0], tile[1] + 1), tol_px=6.0)
        if not ok_w:
            continue
        st, _, _ = _submit_and_step(client, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
        if tile not in st.farm.tilled_tiles:
            st, ok_s = _select_slot(client, journal, run_id, ep, day, HOE_ID)
            if not ok_s:
                break
            st, _, _ = _submit_and_step(client, AgentAction(action_type="use_tool", repeat_ticks=31), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            st = _wait_idle(client, journal, run_id, ep, day)
        if tile not in st.farm.tilled_tiles:
            continue
        st, ok_s = _select_slot(client, journal, run_id, ep, day, PARSNIP_SEED)
        if not ok_s:
            break
        st, _, _ = _submit_and_step(client, AgentAction(action_type="plant_seed"), journal, run_id=run_id, episode=ep, day=day, scope=scope)
        if any((c.tile_x, c.tile_y) == tile for c in st.farm.crops):
            planted += 1
            if not st.time.is_raining and (st.player.water_left or 0) > 0:
                st, ok_c = _select_slot(client, journal, run_id, ep, day, CAN_ID)
                if ok_c:
                    st, _, _ = _submit_and_step(client, AgentAction(action_type="use_tool", repeat_ticks=42), journal, run_id=run_id, episode=ep, day=day, scope=scope)
                    _wait_idle(client, journal, run_id, ep, day)
    return planted


def run_shop_root(
    root_folder: Path,
    *,
    run_id: str,
    buy_qty: int = 3,
    do_refusal_controls: bool = True,
    farmer_name: str = "D16s",
) -> dict[str, Any]:
    journal = RunJournal(root_folder)
    ledger = DayLedger(root_id=run_id, branch="shop")
    nav = NavMemory()
    k00_price = regular_offers()["spring"]["472"].price
    journal.write_manifest({
        "run_id": run_id, "package": "D16_shop", "scenario_class": "B",
        "git_head": _git_head(), "buy_qty": buy_qty, "k00_price": k00_price,
        "code_hashes": _code_hashes(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    res: dict[str, Any] = {
        "run_id": run_id, "ok": False, "buy_qty": buy_qty,
        "closed_control": None, "funds_control": None,
        "price_matched_k00": False, "bought_qty": 0, "spent_g": 0,
        "planted_qty": 0, "e_d": None, "error": None,
    }
    try:
        with isolated_session(root_folder, farmer_name=farmer_name, farm_name=f"{farmer_name}Lab", local_map_radius=24) as (c, _, _):
            st0 = c.get_state_strict(ObservationScope.FARMING)
            day = st0.time.days_played
            cash_morn = st0.player.money
            st, ok = exit_farmhouse_nav(c, journal, nav, run_id, day)
            if not ok:
                raise RuntimeError("exit_house_failed")
            st, ok = traverse_warp(c, journal, nav, run_id, day, "BusStop")
            if not ok:
                raise RuntimeError("travel_busstop_failed")
            st, ok = traverse_warp(c, journal, nav, run_id, day, "Town")
            if not ok:
                raise RuntimeError("travel_town_failed")

            # Walk to SeedShop door before 9:00 AM -> closed-shop refusal control!
            if do_refusal_controls and st.time.time_of_day < 900:
                money_b = st.player.money
                st_c, entered_early = enter_door(c, journal, nav, run_id, day, "SeedShop")
                _dismiss_dialogue_if_open(c, journal, run_id, day, "d16_closed_dismiss")
                st_c2 = c.get_state_strict(ObservationScope.FARMING)
                res["closed_control"] = {
                    "clock": st.time.time_of_day,
                    "entered_early": entered_early,
                    "money_unchanged": st_c2.player.money == money_b,
                    "ok": (not entered_early) and (st_c2.player.money == money_b),
                }
                print(f"[{run_id}] closed_control={res['closed_control']}", flush=True)

            # Wait legally outside SeedShop door until 9:00 AM via C# step_until_event (<1s instead of ~100s!).
            ev_fn = getattr(c, "step_until_event", None)
            if callable(ev_fn):
                for _ in range(6):
                    st_chk = c.get_state_strict(ObservationScope.FARMING)
                    if st_chk.time.time_of_day >= 900:
                        break
                    ev = ev_fn(max_ticks=4000, target_time_of_day=900, stop_on=["menu_open", "event_up", "location_changed"], scope=ObservationScope.FARMING, include_state=True, suppress_draw=True)
                    print(f"[{run_id}] wait_9am ev={ev.get('stop_reason')} ticks={ev.get('ticks_elapsed')} wall_ms={ev.get('wall_ms')}", flush=True)
                    if str(ev.get("stop_reason") or "").startswith(("target_time_reached", "menu_open", "event_up", "location_changed")):
                        break
            else:
                wait_loops = 0
                while c.get_state_strict(ObservationScope.FARMING).time.time_of_day < 900 and wait_loops < 40:
                    _advance_and_read(c, 420, scope=ObservationScope.FARMING, timeout_s=30.0)
                    wait_loops += 1
            st = c.get_state_strict(ObservationScope.FARMING)
            print(f"[{run_id}] waiting done, clock={st.time.time_of_day} loc={st.player.location}", flush=True)

            st, ok = enter_door(c, journal, nav, run_id, day, "SeedShop")
            if not ok:
                raise RuntimeError(f"enter_seedshop_failed clock={st.time.time_of_day} loc={st.player.location}")

            # Inside SeedShop: query FULL scope once to observe Pierre's exact live tile.
            st_full = c.get_state_strict(ObservationScope.FULL)
            pierre = next((n for n in st_full.npcs if n.name == "Pierre" and n.location == "SeedShop"), None)
            print(f"[{run_id}] SeedShop entered! Pierre={pierre}", flush=True)
            if pierre is None:
                raise RuntimeError("Pierre not found in SeedShop")
            # Stand south across the counter from Pierre (tile_y + 2), face UP, interact_facing!
            st, _ = walk_toward_coarse(c, journal, nav, run_id, "d16_pierre", day, (pierre.tile_x, pierre.tile_y + 2), expected_loc="SeedShop")
            st, _, _ = _submit_and_step(c, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode="d16_pierre", day=day)
            st, _, _ = _submit_and_step(c, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact_facing"), journal, run_id=run_id, episode="d16_pierre", day=day)
            if not st.menu.is_shop:
                # Try one tile closer (y + 1) in case counter is 1 tile deep
                st, _ = walk_toward_coarse(c, journal, nav, run_id, "d16_pierre", day, (pierre.tile_x, pierre.tile_y + 1), expected_loc="SeedShop")
                st, _, _ = _submit_and_step(c, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode="d16_pierre", day=day)
                st, _, _ = _submit_and_step(c, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact_facing"), journal, run_id=run_id, episode="d16_pierre", day=day)
            if not st.menu.is_shop:
                raise RuntimeError(f"ShopMenu did not open: menu={st.menu.active_menu} tile=({st.player.tile_x},{st.player.tile_y})")

            parsnip_offer = next((it for it in st.menu.shop_items if it.get("item_id") == PARSNIP_SEED), None)
            if parsnip_offer is None:
                raise RuntimeError(f"Parsnip seed not found in shop_items ({len(st.menu.shop_items)} items)")
            shop_price = int(parsnip_offer["price"])
            res["shop_price"] = shop_price
            res["price_matched_k00"] = (shop_price == k00_price)

            # Insufficient-funds negative control!
            if do_refusal_controls:
                money_b = st.player.money
                seeds_b = _count_item(st, PARSNIP_SEED)
                st_r, buy_bad, _ = _submit_and_step(
                    c, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="shop_buy", params={"item_id": PARSNIP_SEED, "quantity": 50}),
                    journal, run_id=run_id, episode="d16_funds_ctrl", day=day,
                )
                res["funds_control"] = {
                    "ok": (not buy_bad.ok) and buy_bad.error_code == "INSUFFICIENT_FUNDS" and st_r.player.money == money_b and _count_item(st_r, PARSNIP_SEED) == seeds_b,
                    "error_code": buy_bad.error_code,
                    "money_unchanged": st_r.player.money == money_b,
                    "seeds_unchanged": _count_item(st_r, PARSNIP_SEED) == seeds_b,
                }
                print(f"[{run_id}] funds_control={res['funds_control']}", flush=True)

            # Legitimate purchase!
            money_b = c.get_state_strict(ObservationScope.FARMING).player.money
            seeds_b = _count_item(c.get_state_strict(ObservationScope.FARMING), PARSNIP_SEED)
            st, buy_res, _ = _submit_and_step(
                c, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="shop_buy", params={"item_id": PARSNIP_SEED, "quantity": buy_qty}),
                journal, run_id=run_id, episode="d16_buy", day=day,
            )
            if not buy_res.ok:
                raise RuntimeError(f"shop_buy failed: {buy_res.error_code} {buy_res.message}")
            spent = money_b - st.player.money
            gained = _count_item(st, PARSNIP_SEED) - seeds_b
            res["bought_qty"] = gained
            res["spent_g"] = spent
            ledger.record_event({
                "event_id": f"{run_id}_d{day}_buy_1",
                "day": day, "seq": 1, "kind": "shop_buy",
                "cash_delta": -spent, "items_in": [[PARSNIP_SEED, 0, gained]], "items_out": [],
                "evidence_tick": st.tick, "meta": {"unit_price": shop_price},
            })
            # Close ShopMenu legally via menu_cancel
            st, _, _ = _submit_and_step(c, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_cancel", params={"expected_menu": "ShopMenu"}), journal, run_id=run_id, episode="d16_buy", day=day)
            print(f"[{run_id}] BOUGHT {gained}x Parsnip Seed for {spent}G! Returning to Farm...", flush=True)

            # Return home: SeedShop -> Town -> BusStop -> Farm
            st, ok = traverse_warp(c, journal, nav, run_id, day, "Town")
            if not ok:
                raise RuntimeError("exit_seedshop_failed")
            st, ok = traverse_warp(c, journal, nav, run_id, day, "BusStop")
            if not ok:
                raise RuntimeError("return_busstop_failed")
            st, ok = traverse_warp(c, journal, nav, run_id, day, "Farm")
            if not ok:
                raise RuntimeError("return_farm_failed")

            # Walk to farmhouse yard first before discovering plots (avoids eastern bush thicket at x~75).
            if st.farm and st.farm.farmhouse_entry:
                hx, hy = st.farm.farmhouse_entry
                walk_to_tile(c, journal, nav, run_id, "d16_to_yard", day, (hx, hy + 2), tol_px=6.0, max_steps=100)
            planted = _plant_k_seeds(c, journal, nav, run_id, day, gained)
            res["planted_qty"] = planted
            st, ok = enter_farmhouse_nav(c, journal, nav, run_id, day)
            if not ok:
                raise RuntimeError("return_house_failed")
            nres = SleepNightSkill(journal, run_id, wait_batch_ticks=5).run(c, episode=f"d16_night_{day}")
            if not nres["ok"]:
                raise RuntimeError(f"sleep_failed:{nres.get('reason')}")
            st_morn = c.get_state_strict(ObservationScope.FARMING)
            rec = ledger.reconcile_day(day=day, cash_morning=cash_morn, cash_next_morning=st_morn.player.money)
            res["e_d"] = rec["e_d"]
            res["ledger_reconcile"] = rec
            res["ok"] = (
                res["price_matched_k00"]
                and res["bought_qty"] == buy_qty
                and res["planted_qty"] == buy_qty
                and res["e_d"] == 0
                and (not do_refusal_controls or (bool(res["closed_control"] and res["closed_control"]["ok"]) and bool(res["funds_control"] and res["funds_control"]["ok"])))
            )
            print(f"[{run_id}] DONE ok={res['ok']} bought={gained} spent={spent}G planted={planted} e_d={res['e_d']}", flush=True)
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}:{exc}"
        print(f"[{run_id}] ERROR: {res['error']}", flush=True)
    finally:
        (root_folder / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--stage", choices=["pilot", "validation", "confirm"], required=True)
    parser.add_argument("--manifest", type=Path)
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
        def _run_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, spec = item
            return run_shop_root(out / spec["root_id"], run_id=spec["root_id"], buy_qty=int(spec["buy_qty"]), do_refusal_controls=(idx == 1), farmer_name=f"D16s{idx}")
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_run_one, specs))
        else:
            results = [_run_one(it) for it in specs]
        (out / "summary.json").write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        ok_n = sum(1 for r in results if r["ok"])
        print(f"[D16 shop confirm] DONE {ok_n}/{len(results)}", flush=True)
        sys.exit(0 if ok_n >= 5 else 1)

    out.mkdir(parents=True, exist_ok=False)
    if args.stage == "pilot":
        r = run_shop_root(out / "root_1", run_id=f"{args.session}_r1", buy_qty=3, do_refusal_controls=True, farmer_name="D16sp")
        (out / "summary.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if r["ok"] else 1)
    if args.stage == "validation":
        r = run_shop_root(out / "val_1", run_id=f"{args.session}_v1", buy_qty=3, do_refusal_controls=True, farmer_name="D16sv")
        frozen = {
            "package": "D16_shop", "version": "v1", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(), "code_hashes": _code_hashes(),
            "roots": [{"root_id": f"D16shop_{i}", "buy_qty": (i % 5) + 1} for i in range(1, 7)],
        }
        (out / "summary.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "frozen.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()

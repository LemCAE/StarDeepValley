"""D16 Branch 2: Natural Bamboo Pole acquisition (Spring 2 Beach), cast, bite, PDFishing, ship."""

from __future__ import annotations

import argparse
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
)
from stardeep.agent.farm_nav import NavMemory, enter_farmhouse_nav, exit_farmhouse_nav, walk_to_tile
from stardeep.agent.travel import traverse_warp, wait_until_location_ready, walk_toward_coarse
from stardeep.protocol import ActionLevel, AgentAction, ObservationScope
from stardeep.recording.day_ledger import DayLedger, RunJournal, inventory_multiset, sha256_file
from stardeep.skills.daily import SleepNightSkill, _advance_and_read, _submit_and_step, validate_save_folder_name
from stardeep.skills.fishing import PDFishing


def _is_shippable_fish_or_trash(it: Any) -> bool:
    return (not it.is_tool) and (it.category in ("-4", "Fish") or "fish" in it.category.lower())


def _select_fish_slot(client: Any, journal: RunJournal, run_id: str, ep: str, day: int) -> tuple[Any, int | None]:
    scope = ObservationScope.FARMING
    st = client.get_state_strict(scope)
    slot = next((i.slot for i in st.player.inventory if _is_shippable_fish_or_trash(i)), None)
    if slot is None:
        return st, None
    if st.player.current_tool_index != slot:
        st, _, _ = _submit_and_step(client, AgentAction(action_type="select_slot", params={"slot": slot}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
    return st, slot


def ship_caught_fish(client: Any, journal: RunJournal, nav: NavMemory, ledger: DayLedger, run_id: str, day: int) -> dict[str, Any]:
    """Walk to Farm ShippingBin, ship caught fish via native leftClicked(), return count shipped."""
    scope = ObservationScope.FARMING
    ep = f"d16_fish_ship_d{day}"
    st = client.get_state_strict(scope)
    if st.player.location != "Farm" or not st.farm or not st.farm.shipping_bin_location:
        return {"ok": False, "shipped": 0, "reason": "not_on_farm_or_no_bin"}
    bx, by = st.farm.shipping_bin_location
    reached = False
    for stance in ((bx, by + 1), (bx + 1, by + 1)):
        st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, stance, tol_px=6.0)
        if ok_w:
            reached = True
            break
    if not reached:
        return {"ok": False, "shipped": 0, "reason": "unreachable_bin"}
    st, _, _ = _submit_and_step(client, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
    shipped = 0
    seq = 1
    for _ in range(6):
        st, slot = _select_fish_slot(client, journal, run_id, ep, day)
        if slot is None:
            break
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
                "event_id": f"{run_id}_d{day}_fish_ship_{seq}",
                "day": day, "seq": seq, "kind": "ship_in",
                "cash_delta": 0, "items_in": items_in, "items_out": [],
                "evidence_tick": st.tick,
            })
            seq += 1
    return {"ok": shipped > 0, "shipped": shipped, "reason": "shipped" if shipped > 0 else "nothing_shipped"}


def _code_hashes() -> dict[str, str]:
    h = _d13_code_fingerprint()
    for p in (
        Path(__file__),
        ROOT / "src/stardeep/agent/farm_nav.py",
        ROOT / "src/stardeep/agent/travel.py",
        ROOT / "src/stardeep/skills/fishing.py",
    ):
        if p.exists():
            h[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    return h


def _find_rod_slot(state: Any) -> int | None:
    for it in state.player.inventory:
        if it.is_tool and ("rod" in it.name.lower() or "pole" in it.name.lower() or "fishingrod" in it.item_id.lower()):
            return it.slot
    return None


def _is_fish_item(it: Any) -> bool:
    return (not it.is_tool) and (it.category in ("-4", "Fish") or "fish" in it.category.lower())


def _fish_count(state: Any) -> int:
    return sum(i.quantity for i in state.player.inventory if _is_fish_item(i))


def _clear_event_or_dialogue(client: Any, journal: RunJournal, run_id: str, day: int, ep: str, max_loops: int = 80) -> Any:
    """Legally skip skippable cutscenes or advance non-question dialogues until control returns."""
    scope = ObservationScope.FULL
    st = client.get_state_strict(scope)
    for _ in range(max_loops):
        if not st.event.in_event and st.menu.active_menu is None and st.player.can_move:
            return st
        if st.event.in_event and st.event.skippable:
            st, _, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="skip_event"), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            st = wait_until_location_ready(client, scope=scope, max_polls=25)
            continue
        if st.menu.is_dialogue and not st.menu.is_question:
            if st.menu.transitioning or st.menu.safety_timer > 0:
                st, _ = _advance_and_read(client, 4, scope=scope)
                st = client.get_state_strict(scope)
                continue
            st, _, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"expected_menu": "DialogueBox"}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            continue
        st, _ = _advance_and_read(client, 6, scope=scope)
        st = client.get_state_strict(scope)
    return st


def _try_one_cast(client: Any, journal: RunJournal, run_id: str, day: int, attempt: int, fish_dir: int = 2) -> dict[str, Any]:
    """Perform one natural cast -> wait for bite -> hook -> PDFishing -> result."""
    scope = ObservationScope.FULL
    ep = f"d16_fish_d{day}_c{attempt}"
    st = client.get_state_strict(scope)
    rod_slot = _find_rod_slot(st)
    if rod_slot is None:
        return {"ok": False, "outcome": "no_rod"}
    fish_before = _fish_count(st)
    inv_before = inventory_multiset([i.model_dump() for i in st.player.inventory])

    if st.player.current_tool_index != rod_slot:
        st, _, _ = _submit_and_step(client, AgentAction(action_type="select_slot", params={"slot": rod_slot}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
    st, _, _ = _submit_and_step(client, AgentAction(action_type="face", params={"direction": fish_dir}), journal, run_id=run_id, episode=ep, day=day, scope=scope)

    # Start cast charge, release after ~45 ticks (~0.7 power cast well into deep open ocean!).
    st, cast_res, _ = _submit_and_step(client, AgentAction(action_type="cast_rod", repeat_ticks=45), journal, run_id=run_id, episode=ep, day=day, scope=scope)
    if not cast_res.ok:
        return {"ok": False, "outcome": f"cast_failed:{cast_res.error_code}"}
    st, _, _ = _submit_and_step(client, AgentAction(action_type="release_tool"), journal, run_id=run_id, episode=ep, day=day, scope=scope)

    # Use C# event-driven step_until_event for cast arc + bite wait (cuts ~100s polling to <1s!).
    skill = PDFishing()
    skill.reset()
    saw_bite = False
    saw_bar = False
    bar_ticks = 0
    outcome = "timeout"

    ev_fn = getattr(client, "step_until_event", None)
    if callable(ev_fn):
        # Chunk bite wait into 300-tick requests (well under TcpBridgeServer's 15s main-thread timeout!).
        reason = "max_ticks"
        total_wait_t = 0
        total_wait_ms = 0.0
        for _ in range(8):
            ev = ev_fn(
                max_ticks=300,
                stop_on=["fishing_bite", "fishing_caught", "fishing_inactive", "menu_open", "event_up"],
                scope=scope,
                include_state=True,
                suppress_draw=True,
            )
            st = ev["state"]
            reason = str(ev.get("stop_reason") or "")
            total_wait_t += int(ev.get("ticks_elapsed") or 0)
            total_wait_ms += float(ev.get("wall_ms") or 0.0)
            if reason != "max_ticks":
                break
        print(f"  [ev wait] reason={reason} ticks={total_wait_t} wall_ms={total_wait_ms:.1f} last_prof=(del={ev.get('del_ms')}ms bef={ev.get('before_ms')}ms chk={ev.get('check_ms')}ms)", flush=True)
        f = st.fishing
        if f and f.reeling:
            saw_bar = True
        elif f and (f.nibbling or f.hit):
            saw_bite = True
            st, _, _ = _submit_and_step(client, AgentAction(action_type="use_tool", repeat_ticks=1), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            # Advance briefly until BobberBar opens.
            ev2 = ev_fn(max_ticks=120, stop_on=["fishing_reeling", "fishing_caught", "fishing_inactive", "menu_open"], scope=scope, include_state=True, suppress_draw=True)
            st = ev2["state"]
            if st.fishing and st.fishing.reeling:
                saw_bar = True
            elif st.fishing and st.fishing.fish_caught:
                outcome = "caught_no_minigame"
        elif f and f.fish_caught:
            outcome = "caught_no_minigame"
        else:
            outcome = reason or "not_in_water_or_cancelled"
    else:
        st_mid, _ = _advance_and_read(client, 45, scope=scope)
        for poll_i in range(420):
            st = client.get_state_strict(scope)
            f = st.fishing
            if f and f.reeling:
                saw_bar = True
                break
            if f and f.nibbling and not saw_bite:
                saw_bite = True
                st, _, _ = _submit_and_step(client, AgentAction(action_type="use_tool", repeat_ticks=1), journal, run_id=run_id, episode=ep, day=day, scope=scope)
                continue
            if f and f.fish_caught:
                outcome = "caught_no_minigame"
                break
            if f and not f.active and not f.casting and not f.timing_cast and not f.is_fishing and not f.hit:
                outcome = "not_in_water_or_cancelled"
                break
            if poll_i >= 30 and f and not f.is_fishing and not f.casting and not f.timing_cast and not f.casted_in_air and not f.hit and st.player.can_move:
                outcome = "landed_dry_or_reset"
                break
            st, _ = _advance_and_read(client, 4, scope=scope)

    if saw_bar:
        for _ in range(1800):
            st = client.get_state_strict(scope)
            if not (st.fishing and st.fishing.reeling):
                break
            act = skill.select_action(st)
            st, _, _ = _submit_and_step(client, act, journal, run_id=run_id, episode=ep, day=day, scope=scope)
            bar_ticks += 1
        # Wait briefly for catch/escape animation & popup dismissal
        for _ in range(30):
            st = client.get_state_strict(scope)
            if st.menu.active_menu == "ItemGrabMenu":
                # Treasure chest menu opened: close safely so player regains control
                _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"), journal, run_id=run_id, episode=ep, day=day, scope=scope)
                continue
            if st.player.can_move and not (st.fishing and (st.fishing.fish_caught or st.fishing.active)):
                break
            if st.fishing and st.fishing.fish_caught:
                st, ures, _ = _submit_and_step(client, AgentAction(action_type="use_tool"), journal, run_id=run_id, episode=ep, day=day, scope=scope)
                print(f"  [catch dbg] {ures.message}", flush=True)
            st, _ = _advance_and_read(client, 6, scope=scope)
        outcome = "minigame_finished"

    st_end = client.get_state_strict(scope)
    inv_after = inventory_multiset([i.model_dump() for i in st_end.player.inventory])
    fish_after = _fish_count(st_end)
    gained = {f"{k[0]}@q{k[1]}": inv_after[k] - inv_before.get(k, 0) for k in inv_after if inv_after[k] > inv_before.get(k, 0)}
    is_real_fish = (fish_after > fish_before)
    return {
        "ok": is_real_fish,
        "outcome": "fish_caught" if is_real_fish else (outcome if not gained else "trash_or_other"),
        "saw_bite": saw_bite,
        "saw_bar": saw_bar,
        "bar_ticks": bar_ticks,
        "gained": gained,
        "fish_delta": fish_after - fish_before,
    }


def run_fish_root(
    root_folder: Path,
    *,
    run_id: str,
    max_casts: int = 5,
    farmer_name: str = "D16f",
) -> dict[str, Any]:
    journal = RunJournal(root_folder)
    nav = NavMemory()
    journal.write_manifest({
        "run_id": run_id, "package": "D16_fish", "scenario_class": "B",
        "git_head": _git_head(), "max_casts": max_casts,
        "code_hashes": _code_hashes(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    res: dict[str, Any] = {
        "run_id": run_id, "ok": False, "got_rod": False, "attempts": [],
        "fish_caught_count": 0, "shipped_count": 0, "payout_g": 0, "e_d": None,
        "days_fished": 0, "error": None,
    }
    ledger = DayLedger(root_id=run_id, branch="fish")
    try:
        with isolated_session(root_folder, farmer_name=farmer_name, farm_name=f"{farmer_name}Lab", local_map_radius=24) as (c, _, _):
            # Sleep Day 1 -> Day 2 morning naturally (Willy's letter arrives Spring 2!)
            n1 = SleepNightSkill(journal, run_id, wait_batch_ticks=5).run(c, episode="d16_fish_n1")
            if not n1["ok"]:
                raise RuntimeError("sleep_n1_failed")

            st = c.get_state_strict(ObservationScope.FULL)
            day = st.time.days_played
            cash_morn = st.player.money
            st, ok = exit_farmhouse_nav(c, journal, nav, run_id, day)
            if not ok:
                raise RuntimeError("exit_house_failed")
            print(f"[{run_id}] Day {day} mailbox={st.metadata.get('mailbox_count')} next={st.metadata.get('mailbox_next')}", flush=True)
            # Naturally read mailbox (Willy's Spring 2 letter 'spring_2_1' unlocks the Beach Bamboo Pole event!).
            if (st.metadata.get("mailbox_count") or 0) > 0 and st.farm and st.farm.farmhouse_entry:
                hx, hy = st.farm.farmhouse_entry
                mb_tile = (hx + 4, hy + 1)  # Standard farm mailbox right east of porch
                st, ok_mb = walk_to_tile(c, journal, nav, run_id, "d16_mailbox", day, (mb_tile[0], mb_tile[1] + 1), tol_px=6.0)
                if ok_mb:
                    for _ in range(5):
                        st = c.get_state_strict(ObservationScope.FULL)
                        if (st.metadata.get("mailbox_count") or 0) == 0:
                            break
                        st, _, _ = _submit_and_step(c, AgentAction(action_type="face", params={"direction": 0}), journal, run_id=run_id, episode="d16_mailbox", day=day, scope=ObservationScope.FULL)
                        st, _, _ = _submit_and_step(c, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact_facing"), journal, run_id=run_id, episode="d16_mailbox", day=day, scope=ObservationScope.FULL)
                        if st.menu.active_menu is not None:
                            st, _ = _advance_and_read(c, 5, scope=ObservationScope.FULL)
                            st, _, _ = _submit_and_step(c, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu"), journal, run_id=run_id, episode="d16_mailbox", day=day, scope=ObservationScope.FULL)
                st = c.get_state_strict(ObservationScope.FULL)
                print(f"[{run_id}] after mailbox: count={st.metadata.get('mailbox_count')} next={st.metadata.get('mailbox_next')}", flush=True)

            # Travel Farm -> BusStop -> Town -> Beach (triggers Willy's Bamboo Pole cutscene!)
            st, ok = traverse_warp(c, journal, nav, run_id, day, "BusStop", scope=ObservationScope.FULL)
            if not ok:
                raise RuntimeError("travel_busstop_failed")
            st, ok = traverse_warp(c, journal, nav, run_id, day, "Town", scope=ObservationScope.FULL)
            if not ok:
                raise RuntimeError("travel_town_failed")
            # Walk clear of Town's west BusStop border (east to x=43, y=57) before heading south to Beach.
            st, _ = walk_toward_coarse(c, journal, nav, run_id, "d16_town_center", day, (43, 57), scope=ObservationScope.FULL, expected_loc="Town", max_steps=100)
            st, ok = traverse_warp(c, journal, nav, run_id, day, "Beach", scope=ObservationScope.FULL, max_steps=260)
            if not ok or (st.player.location != "Beach" and not st.event.in_event):
                raise RuntimeError(f"travel_beach_failed loc={st.player.location} tile=({st.player.tile_x},{st.player.tile_y})")
            st = _clear_event_or_dialogue(c, journal, run_id, day, "d16_willy_event")
            print(f"[{run_id}] Beach! loc={st.player.location} tile=({st.player.tile_x},{st.player.tile_y}) rod_slot={_find_rod_slot(st)}", flush=True)

            res["got_rod"] = (_find_rod_slot(st) is not None)
            if not res["got_rod"]:
                raise RuntimeError("bamboo_pole_not_received")

            # Stay right on Willy's pier edge (Willy leaves us at (43,36) next to open ocean!).
            m = st.map
            fset = {tuple(t) for t in (m.fishable_tiles if m else [])}
            px, py = st.player.tile_x, st.player.tile_y
            def _dir_water_count(d: int) -> int:
                ddx, ddy = ((0, -1), (1, 0), (0, 1), (-1, 0))[d]
                return sum(1 for k in range(1, 7) if (px + ddx * k, py + ddy * k) in fset)
            scores = {d: _dir_water_count(d) for d in (2, 1, 3, 0)}
            fish_dir = max(scores, key=lambda d: scores[d])
            print(f"[{run_id}] Pier tile=({px},{py}) fishable_nearby={len(fset)} dir_scores={scores} chosen={fish_dir}", flush=True)

            res["days_fished"] = 1
            for attempt in range(1, max_casts + 1):
                ares = _try_one_cast(c, journal, run_id, day, attempt, fish_dir=fish_dir)
                res["attempts"].append(ares)
                print(f"[{run_id}] cast {attempt}/{max_casts}: {ares}", flush=True)
                if ares["ok"]:
                    res["fish_caught_count"] += int(ares["fish_delta"])
                    break

            # Return Beach -> Town -> BusStop -> Farm and ship caught fish + reconcile payout!
            if res["fish_caught_count"] > 0:
                st, ok_t = traverse_warp(c, journal, nav, run_id, day, "Town", scope=ObservationScope.FULL, max_steps=260)
                if not ok_t:
                    raise RuntimeError("return_town_failed")
                st, _ = walk_toward_coarse(c, journal, nav, run_id, "d16_town_to_bus", day, (1, 54), scope=ObservationScope.FULL, expected_loc="Town", max_steps=160)
                st, ok_b = traverse_warp(c, journal, nav, run_id, day, "BusStop", scope=ObservationScope.FULL, max_steps=180)
                if not ok_b:
                    raise RuntimeError("return_busstop_failed")
                st, ok_f = traverse_warp(c, journal, nav, run_id, day, "Farm", scope=ObservationScope.FULL, max_steps=180)
                if not ok_f:
                    raise RuntimeError("return_farm_failed")
                if st.farm and st.farm.farmhouse_entry:
                    hx, hy = st.farm.farmhouse_entry
                    walk_to_tile(c, journal, nav, run_id, "d16_to_yard", day, (hx, hy + 2), tol_px=6.0, max_steps=100)
                ship_res = ship_caught_fish(c, journal, nav, ledger, run_id, day)
                res["shipped_count"] = int(ship_res["shipped"])
                res["ship_res"] = ship_res
                print(f"[{run_id}] ship_res={ship_res}", flush=True)
                st, ok_h = enter_farmhouse_nav(c, journal, nav, run_id, day)
                if not ok_h:
                    raise RuntimeError("return_house_failed")
                n2 = SleepNightSkill(journal, run_id, wait_batch_ticks=5).run(c, episode=f"d16_fish_n{day}")
                if not n2["ok"]:
                    raise RuntimeError(f"sleep_n2_failed:{n2.get('reason')}")
                st_morn = c.get_state_strict(ObservationScope.FARMING)
                ship_menu = next((m for m in (n2.get("menus_handled") or []) if m.get("menu") == "ShippingMenu"), None)
                if ship_menu and len(ship_menu.get("totals") or []) > 5:
                    ship_total = int(ship_menu["totals"][5])
                    items_out = [
                        [str(it.get("item_id", "")), int(it.get("quality", 0)), int(it.get("quantity", 0))]
                        for it in (ship_menu.get("items") or [])
                        if it.get("item_id") and int(it.get("quantity", 0)) > 0
                    ]
                    ledger.record_event({
                        "event_id": f"{run_id}_d{day}_payout_1",
                        "day": day, "seq": 99, "kind": "shipping_payout",
                        "cash_delta": ship_total, "items_in": [], "items_out": items_out,
                        "evidence_tick": ship_menu.get("tick", st_morn.tick),
                    })
                    res["payout_g"] = ship_total
                else:
                    res["payout_g"] = 0
                rec = ledger.reconcile_day(day=day, cash_morning=cash_morn, cash_next_morning=st_morn.player.money)
                res["e_d"] = rec["e_d"]
                res["ledger_reconcile"] = rec
                print(f"[{run_id}] NEXT MORNING money={st_morn.player.money} payout={res['payout_g']}G e_d={res['e_d']}", flush=True)

            res["ok"] = res["got_rod"] and res["fish_caught_count"] >= 1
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
    parser.add_argument("--max-casts", type=int, default=5)
    args = parser.parse_args()
    validate_save_folder_name(args.session)
    out = RUNS / args.session
    if args.stage == "confirm":
        frozen = json.loads(args.manifest.read_text(encoding="utf-8"))
        if frozen.get("code_hashes") != _code_hashes():
            raise RuntimeError("Frozen code hash mismatch!")
        out.mkdir(parents=True, exist_ok=False)
        results = []
        for idx, spec in enumerate(frozen["roots"], 1):
            results.append(run_fish_root(out / spec["root_id"], run_id=spec["root_id"], max_casts=args.max_casts, farmer_name=f"D16f{idx}"))
        (out / "summary.json").write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        ok_n = sum(1 for r in results if r["ok"])
        print(f"[D16 fish confirm] DONE {ok_n}/{len(results)}", flush=True)
        sys.exit(0 if ok_n >= 5 else 1)

    out.mkdir(parents=True, exist_ok=False)
    if args.stage == "pilot":
        r = run_fish_root(out / "root_1", run_id=f"{args.session}_r1", max_casts=args.max_casts, farmer_name="D16fp")
        (out / "summary.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if r["ok"] else 1)
    if args.stage == "validation":
        r = run_fish_root(out / "val_1", run_id=f"{args.session}_v1", max_casts=args.max_casts, farmer_name="D16fv")
        frozen = {
            "package": "D16_fish", "version": "v1", "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_head": _git_head(), "code_hashes": _code_hashes(),
            "roots": [{"root_id": f"D16fish_{i}"} for i in range(1, 7)],
        }
        (out / "summary.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "frozen.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()

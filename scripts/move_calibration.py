"""C01c movement & Scythe calibration suite on a fresh isolated farm."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d15_live import _exec_claim_gift, _exec_plant_one, _exec_water
from d16_shop_live import _dismiss_dialogue_if_open
from daily_live import RUNS, isolated_session
from stardeep.agent.farm_nav import (
    NavMemory,
    _find_tool_slot,
    clear_front_yard_band,
    enter_farmhouse_nav,
    exit_farmhouse_nav,
    walk_to_tile,
)
from stardeep.agent.natural_farm import NaturalFarmState, PARSNIP_SEED, _count_item, find_gift_box_tile
from stardeep.agent.travel import traverse_warp, walk_toward_coarse
from stardeep.protocol import AgentAction, ObservationScope
from stardeep.recording.day_ledger import RunJournal
from stardeep.skills.daily import SleepNightSkill, _advance_and_read, _submit_and_step


def _axis_delta(bp: list[float], ap: list[float], d: int) -> float:
    return (ap[0] - bp[0]) if d == 1 else (bp[0] - ap[0]) if d == 3 else (ap[1] - bp[1]) if d == 2 else (bp[1] - ap[1])


def _episode_stats(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    eps = list(dict.fromkeys(r["episode"] for r in rows if r["episode"].startswith(prefix)))
    reversals = 0
    ineffective = 0
    moves = 0
    for ep in eps:
        mvs = [r for r in rows if r["episode"] == ep and r["action_type"] == "move"]
        dirs = [r["params"].get("direction") for r in mvs]
        if any(dirs[i] is not None and dirs[i - 1] is not None and abs(dirs[i] - dirs[i - 1]) == 2 for i in range(1, len(dirs))):
            reversals += 1
        for r in mvs:
            moves += 1
            bp, ap = r["before"].get("pos"), r["after"].get("pos")
            if bp and ap and abs(ap[0] - bp[0]) + abs(ap[1] - bp[1]) < 0.5:
                ineffective += 1
    return {
        "episodes": len(eps),
        "reversals": reversals,
        "reversal_pct": round(100.0 * reversals / max(1, len(eps)), 1),
        "moves": moves,
        "ineffective_moves": ineffective,
    }


def run_calibration() -> dict[str, Any]:
    folder = RUNS / time.strftime("C01c_movecal_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print("MOVECAL:", folder, flush=True)
    journal = RunJournal(folder)
    nav = NavMemory()
    mem = NaturalFarmState()
    scope = ObservationScope.FARMING
    report: dict[str, Any] = {"run_id": folder.name, "speed_table": [], "single_tile": [], "scythe_test": None}

    with isolated_session(folder, farmer_name="MoveCal", farm_name="MoveCalLab", local_map_radius=24) as (c, _, _):
        # 1. Wait briefly past Day 1 spawn settle, then claim gift & exit house
        _advance_and_read(c, 30, scope=scope)
        st = c.get_state_strict(scope)
        gift = find_gift_box_tile(st)
        ok_g, msg_g = _exec_claim_gift(c, journal, nav, mem, folder.name, 1, gift)
        _advance_and_read(c, 120, scope=scope)
        _dismiss_dialogue_if_open(c, journal, folder.name, 1, "gift")
        st, ok_out = exit_farmhouse_nav(c, journal, nav, folder.name, 1)
        assert ok_out, "exit_house_failed"

        # 2. Per-tick straight-line speed check along open porch highway y=17 (west -> east -> west)
        hx, hy = st.farm.farmhouse_entry
        for t in (1, 2, 3, 4, 6, 8, 12, 24):
            d = 1 if (st.player.tile_x < hx + 1) else 3
            st_b = c.get_state_strict(scope)
            st_a, _, info = _submit_and_step(
                c, AgentAction(action_type="move", params={"direction": d}, repeat_ticks=t),
                journal, run_id=folder.name, episode="cal_speed", day=1, scope=scope,
            )
            dp = _axis_delta([st_b.player.x, st_b.player.y], [st_a.player.x, st_a.player.y], d)
            actual_t = st_a.tick - st_b.tick
            row = {
                "requested_ticks": t,
                "actual_ticks": actual_t,
                "dir": d,
                "disp_px": round(dp, 2),
                "px_per_tick": round(dp / max(1, actual_t), 3),
            }
            report["speed_table"].append(row)
            print("SPEED:", row, flush=True)
            st = st_a

        # 3. Single-tile 4-direction accuracy & L-shape turn on porch lane
        walk_to_tile(c, journal, nav, folder.name, "cal_center", 1, (hx, hy + 2), tol_px=6.0)
        for d, dx, dy in ((1, 1, 0), (2, 0, 1), (3, -1, 0), (0, 0, -1)):
            st0 = c.get_state_strict(scope)
            tgt = (st0.player.tile_x + dx, st0.player.tile_y + dy)
            st1, okw = walk_to_tile(c, journal, nav, folder.name, f"cal_single_{d}", 1, tgt, tol_px=6.0, max_steps=20)
            row = {
                "dir": d, "from": [st0.player.tile_x, st0.player.tile_y],
                "target": list(tgt), "landed": [st1.player.tile_x, st1.player.tile_y],
                "ok": okw, "ticks": st1.tick - st0.tick,
            }
            report["single_tile"].append(row)
            print("SINGLE:", row, flush=True)

        # 4. Scythe weed-cutting test (0 stamina!)
        st = c.get_state_strict(scope)
        weeds = [
            o for o in st.map.interactables
            if "weed" in o.name.lower() and hx - 5 <= o.tile_x <= hx + 5 and hy + 2 <= o.tile_y <= hy + 7
        ]
        if weeds:
            w = weeds[0]
            for d, (ax, ay) in ((2, (w.tile_x, w.tile_y - 1)), (1, (w.tile_x - 1, w.tile_y)), (3, (w.tile_x + 1, w.tile_y)), (0, (w.tile_x, w.tile_y + 1))):
                inb, okp = nav.is_passable(st, ax, ay)
                if not (inb and okp):
                    continue
                st, okw = walk_to_tile(c, journal, nav, folder.name, "cal_scythe", 1, (ax, ay), tol_px=6.0, max_steps=40)
                if not okw:
                    continue
                slot = _find_tool_slot(st, "scythe")
                if slot is None:
                    break
                st, _, _ = _submit_and_step(c, AgentAction(action_type="select_slot", params={"slot": slot}), journal, run_id=folder.name, episode="cal_scythe", day=1, scope=scope)
                st, _, _ = _submit_and_step(c, AgentAction(action_type="face", params={"direction": d}), journal, run_id=folder.name, episode="cal_scythe", day=1, scope=scope)
                stam_b = st.player.stamina
                st, res, _ = _submit_and_step(c, AgentAction(action_type="use_tool", repeat_ticks=24), journal, run_id=folder.name, episode="cal_scythe", day=1, scope=scope)
                st, _ = _advance_and_read(c, 10, scope=scope)
                still = any(o.tile_x == w.tile_x and o.tile_y == w.tile_y for o in st.map.interactables)
                report["scythe_test"] = {
                    "ok": not still, "weed_tile": [w.tile_x, w.tile_y], "weed_id": w.object_id,
                    "stamina_before": stam_b, "stamina_after": st.player.stamina, "msg": res.message,
                }
                print("SCYTHE:", report["scythe_test"], flush=True)
                break

        # 5. Clear front yard + plant 15 + water next morning
        clr = clear_front_yard_band(c, journal, nav, folder.name, 1, max_clears=12, extended=True)
        planted_fails = 0
        for _ in range(18):
            st = c.get_state_strict(scope)
            if _count_item(st, PARSNIP_SEED) == 0:
                break
            ok_p, _ = _exec_plant_one(c, journal, nav, mem, folder.name, 1, 15)
            if not ok_p:
                planted_fails += 1
        st = c.get_state_strict(scope)
        report["day1_planted"] = len(st.farm.crops)
        report["day1_cleared"] = clr
        report["day1_plant_fails"] = planted_fails

        # 6. Return home & sleep (test house entry + bed walk!)
        st, ok_h = enter_farmhouse_nav(c, journal, nav, folder.name, 1)
        night = SleepNightSkill(journal, folder.name, wait_batch_ticks=5).run(c, episode="cal_sleep_d1")
        report["day1_home_ok"] = ok_h
        report["day1_sleep_ok"] = bool(night["ok"])

        # 7. Day 2 water all 15 + Town -> Beach cross-map check
        st2 = c.get_state_strict(scope)
        dry = [(cr.tile_x, cr.tile_y) for cr in st2.farm.crops if not cr.watered and not cr.dead]
        wat_ok = 0
        for tile in dry:
            ok_w, _ = _exec_water(c, journal, nav, folder.name, 2, tile)
            wat_ok += int(ok_w)
        report["day2_watered"] = f"{wat_ok}/{len(dry)}"

        t0 = time.monotonic()
        st_b, ok_bus = traverse_warp(c, journal, nav, folder.name, 2, "BusStop")
        st_t, ok_town = traverse_warp(c, journal, nav, folder.name, 2, "Town") if ok_bus else (st_b, False)
        if ok_town:
            walk_toward_coarse(c, journal, nav, folder.name, "cal_town_mid", 2, (43, 57), expected_loc="Town", max_steps=120)
            st_bc, ok_beach = traverse_warp(c, journal, nav, folder.name, 2, "Beach", max_steps=260)
        else:
            st_bc, ok_beach = st_t, False
        report["town_to_beach"] = {
            "bus_ok": ok_bus, "town_ok": ok_town, "beach_ok": ok_beach,
            "final_loc": st_bc.player.location, "wall_s": round(time.monotonic() - t0, 2),
        }
        print("BEACH:", report["town_to_beach"], flush=True)

    rows = [json.loads(l) for l in (folder / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
    report["plant_stats"] = _episode_stats(rows, "d15_d1_plant_")
    report["water_stats"] = _episode_stats(rows, "d15_d2_water_")
    report["sleep_stats"] = _episode_stats(rows, "cal_sleep_d1")
    report["house_entry_stats"] = _episode_stats(rows, "d15_d1_enter_house")
    (folder / "calibration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    run_calibration()

"""Local AI player (C01c), isolated spring days 1-3. No personal saves or unapproved external API."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import threading
from time import monotonic, sleep, strftime
from typing import Any

from d15_live import _code_hashes, _exec_claim_gift, _exec_harvest, _exec_plant_one, _exec_water
from d16_fish_live import _is_shippable_fish_or_trash
from d16_shop_live import _dismiss_dialogue_if_open
from d16_week_live import (
    _code_hashes as week_hashes,
    _ensure_on_farm,
    _exec_buy_and_plant,
    _exec_fish,
    _find_rod_slot,
    _shop_open_today,
)
from daily_live import ROOT, RUNS, _git_head, isolated_session
from stardeep.agent.farm_nav import (
    NavMemory,
    clear_front_yard_band,
    count_front_yard_debris,
    discover_clear_plots,
    enter_farmhouse_nav,
    walk_to_tile,
)
from stardeep.agent.natural_farm import (
    PARSNIP_HARVEST,
    PARSNIP_SEED,
    NaturalFarmState,
    _count_item,
    find_gift_box_tile,
)
from stardeep.agent.solo import OFFERS, OpenAICompatConfig, choose_local_with_retry, choose_openai_compat
from stardeep.monitor.app import MonitorState, create_monitor_app
from stardeep.protocol import ActionLevel, AgentAction, ObservationScope
from stardeep.recording.day_ledger import DayLedger, RunJournal, inventory_multiset, sha256_file
from stardeep.skills.daily import SleepNightSkill, _advance_and_read, _submit_and_step, game_clock_minutes

BUY_OFFERS = (("buy_1", 1), ("buy_2", 2), ("buy_4", 4))
MAX_FISH_TRIPS_PER_DAY = 3
CAN_ID = "(T)WateringCan"


def _fish_count(state: Any) -> int:
    return sum(i.quantity for i in state.player.inventory if _is_shippable_fish_or_trash(i))


def _shippable_summary(state: Any, *, keep_fish: bool = False) -> dict[str, int]:
    out: dict[str, int] = {}
    parsnips = _count_item(state, PARSNIP_HARVEST)
    if parsnips > 0:
        out["parsnip"] = parsnips
    if not keep_fish:
        fish = _fish_count(state)
        if fish > 0:
            out["fish"] = fish
    return out


def _forage_tiles(state: Any) -> list[tuple[int, int]]:
    if not state.map:
        return []
    px, py = state.player.tile_x, state.player.tile_y
    tiles = [(o.tile_x, o.tile_y) for o in state.map.interactables if o.kind == "forage"]
    tiles.sort(key=lambda t: abs(t[0] - px) + abs(t[1] - py))
    return tiles


def _movement_episode_stats(actions_path: Path, prefix: str) -> dict[str, Any]:
    if not actions_path.exists():
        return {"episodes": 0, "reversals": 0, "reversal_pct": 0.0, "moves": 0, "ineffective_moves": 0}
    rows = [json.loads(l) for l in actions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    eps = list(dict.fromkeys(r["episode"] for r in rows if str(r.get("episode", "")).startswith(prefix)))
    reversals = 0
    ineffective = 0
    moves = 0
    for ep in eps:
        mvs = [r for r in rows if r["episode"] == ep and r.get("action_type") == "move"]
        dirs = [r.get("params", {}).get("direction") for r in mvs]
        if any(dirs[i] is not None and dirs[i - 1] is not None and abs(dirs[i] - dirs[i - 1]) == 2 for i in range(1, len(dirs))):
            reversals += 1
        for r in mvs:
            moves += 1
            bp, ap = r.get("before", {}).get("pos"), r.get("after", {}).get("pos")
            if bp and ap and abs(ap[0] - bp[0]) + abs(ap[1] - bp[1]) < 0.5:
                ineffective += 1
    return {
        "episodes": len(eps),
        "reversals": reversals,
        "reversal_pct": round(100.0 * reversals / max(1, len(eps)), 1),
        "moves": moves,
        "ineffective_moves": ineffective,
    }


def snapshot(state: Any, mem: NaturalFarmState) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    """Core snapshot compatible with both lesson and spring modes."""
    crops = state.farm.crops if state.farm else []
    dry = [
        (x.tile_x, x.tile_y) for x in crops
        if not x.watered and not x.ready_to_harvest and not x.dead and not state.time.is_raining
    ]
    return {
        "spring_day": state.time.day_of_month,
        "clock": state.time.time_of_day,
        "place": state.player.location,
        "energy": state.player.stamina,
        "cash": state.player.money,
        "rain": state.time.is_raining,
        "seeds": _count_item(state, PARSNIP_SEED),
        "planted": len(crops),
        "dry": len(dry),
        "water_left": state.player.water_left,
        "gift": None if mem.gift_claimed else find_gift_box_tile(state),
    }, dry


def spring_snapshot(
    state: Any,
    mem: NaturalFarmState,
    *,
    keep_fish: bool = False,
    yard_clears_today: int = 0,
    fish_trips_today: int = 0,
    shop_trip_today: bool = False,
    last_payout: int = 0,
    activities_done_today: list[str] | None = None,
) -> tuple[dict[str, Any], list[tuple[int, int]], list[tuple[int, int]]]:
    """Enriched observation separating bag space, open plots, debris, remaining time/energy, and shop status."""
    obs, dry = snapshot(state, mem)
    crops = state.farm.crops if state.farm else []
    ripe = [(c.tile_x, c.tile_y) for c in crops if c.ready_to_harvest and not c.dead]
    on_farm = state.player.location == "Farm"
    open_plots = len(discover_clear_plots(state, count=20)) if on_farm else None
    yard_debris = count_front_yard_debris(state, extended=True) if on_farm else None
    forage_n = len(_forage_tiles(state)) if on_farm else 0
    refill_n = len(state.map.refill_tiles) if (on_farm and state.map) else 0
    bin_items = (
        sum(int(it.get("quantity", 0)) for it in (state.farm.shipping_bin_items or []))
        if state.farm else 0
    )
    shop_open_today = _shop_open_today(state.time.day_of_month)
    cur_min = game_clock_minutes(obs["clock"])
    hours_left = round(max(0.0, (22 * 60 - cur_min) / 60.0), 1)
    max_st = max(1.0, float(state.player.max_stamina or 270.0))
    obs.update(
        hours_left=hours_left,
        energy_pct=round(100.0 * float(obs["energy"]) / max_st, 1),
        bag_free_slots=max(0, 12 - len(state.player.inventory)),
        open_plot_tiles=open_plots,
        yard_debris=yard_debris,
        yard_clears_today=yard_clears_today,
        forage_visible=forage_n,
        can_refill_visible=(refill_n > 0),
        ripe=len(ripe),
        bag_parsnips=_count_item(state, PARSNIP_HARVEST),
        bag_fish=_fish_count(state),
        keep_items=["fish"] if keep_fish else [],
        shippable_items=_shippable_summary(state, keep_fish=keep_fish),
        bin_items=bin_items,
        shop_open_today=shop_open_today,
        shop_open_now=bool(shop_open_today and 900 <= obs["clock"] < 1700),
        shop_trip_today=shop_trip_today,
        rod=_find_rod_slot(state) is not None,
        fish_trips_today=fish_trips_today,
        trip_today=False,
        last_payout=last_payout,
        activities_done_today=list(activities_done_today or []),
    )
    return obs, dry, ripe


def candidates(obs: dict[str, Any], mem: NaturalFarmState, *, spring: bool = False) -> dict[str, str]:
    choices: dict[str, str] = {}
    bag_free = obs.get("bag_free_slots", obs.get("free_slots", 0))
    fish_trips = obs.get("fish_trips_today", 0)
    if obs["clock"] < 1900 and obs["energy"] >= 30 and mem.zero_progress_streak < 3:
        if obs["gift"]:
            choices["claim_gift"] = OFFERS["claim_gift"]
        if spring and not obs["gift"]:
            yard_debris = obs.get("yard_debris")
            yard_clears = obs.get("yard_clears_today", 1 if obs.get("yard_checked") else 0)
            debris_needs_work = (yard_debris is None and not obs.get("yard_checked")) or (
                yard_debris is not None and yard_debris > 0
            )
            if debris_needs_work and yard_clears < 3 and obs["energy"] >= 40:
                deb_txt = "待出门查看" if yard_debris is None else f"{yard_debris}处"
                choices["clear"] = f"出门按最近邻清理门前荒地（杂物：{deb_txt}，最多十处），腾出空间与木石，不直接产生现金"
            if obs.get("forage_visible", 0) > 0 and bag_free >= 1:
                choices["forage"] = f"就近采集农场上的野生采集物（当前可见 {obs['forage_visible']} 处）"
            if obs.get("ripe", 0) > 0:
                choices["harvest"] = f"收割已成熟的防风草（当前 {obs['ripe']} 株成熟）"
            if obs.get("shippable_items"):
                choices["ship"] = OFFERS["ship"] + "；投箱后今天仍可继续其他活动"
            if (obs.get("water_left") or 0) <= 10 and obs.get("can_refill_visible"):
                choices["refill_can"] = f"去农场池塘把水壶灌满（当前余水 {obs.get('water_left')}）"
            if (
                obs["spring_day"] >= 2
                and obs["clock"] < 1830
                and bag_free >= (1 if obs.get("rod") else 2)
                and obs["energy"] >= 45
            ):
                choices["fish"] = (
                    f"去海边用竹竿继续钓鱼后返回（今日已钓 {fish_trips} 趟；只受时间、体力和背包空位限制）"
                    if obs.get("rod")
                    else "去海边找威利领竹竿并尝试钓鱼后返回（可获鱼卖钱或保留）"
                )
            if (
                obs.get("shop_open_today")
                and not obs.get("shop_trip_today")
                and obs["clock"] < 1530
                and bag_free >= 1
                and obs["energy"] >= 35
            ):
                for key, qty in BUY_OFFERS:
                    if obs["cash"] >= 20 * qty:
                        choices[key] = OFFERS[key]
        if obs["seeds"] and (spring or obs["planted"] < 4):
            choices["plant"] = (
                f"使用已有种子继续开地播种并浇水（剩余 {obs['seeds']} 包，本次最多五格，下雨天免浇）"
                if spring else OFFERS["plant"]
            )
        if obs["dry"] and obs["water_left"] and not obs.get("rain"):
            choices["water"] = (
                f"给尚缺水的田地浇水（当前还有 {obs['dry']} 格缺水，本次最多五格）"
                if spring else "给一格缺水作物浇水"
            )
    sleep_desc = (
        f"立即结束今天（当前余 {obs.get('hours_left', '?')} 小时）。出货箱有 {obs.get('bin_items', 0)} 件将明早结算；背包物品留到明天。"
        if spring and obs.get("bin_items", 0) > 0
        else (
            f"立即结束今天（当前余 {obs.get('hours_left', '?')} 小时）。出货箱为空，睡觉不会结算货款，背包物品留到明天。"
            if spring
            else OFFERS["return_sleep"]
        )
    )
    return {k: v for k, v in choices.items() if mem.retry_counts.get(k, 0) < 2} | {
        "return_sleep": sleep_desc
    }


def classify_offers(offers: dict[str, str]) -> str:
    non_sleep = [k for k in offers if k != "return_sleep"]
    if not non_sleep:
        return "single_option"
    if len(non_sleep) == 1:
        return "work_or_sleep"
    return "multi_work"


def farm_batch(args: tuple[Any, ...], mem: NaturalFarmState, task: str, dry: list[tuple[int, int]], count: int) -> tuple[bool, str]:
    client, journal, nav, run, day = args
    completed = 0
    skips = 0
    last_err = ""
    if task == "plant":
        for _ in range(count + 2):
            if completed >= count:
                break
            st = client.get_state_strict(ObservationScope.FARMING)
            if st.player.stamina < 30 or st.time.time_of_day >= 1900 or st.menu.active_menu:
                break
            if not _count_item(st, PARSNIP_SEED):
                break
            n = len(st.farm.crops) if st.farm else 0
            ok, msg = _exec_plant_one(client, journal, nav, mem, run, day, n + (count - completed))
            if ok:
                completed += 1
            elif msg in ("unreachable_plot", "till_failed") and skips < 2:
                skips += 1
                last_err = msg
                continue
            else:
                last_err = msg
                break
    else:
        for tile in dry:
            if completed >= count:
                break
            st = client.get_state_strict(ObservationScope.FARMING)
            if st.player.stamina < 30 or st.time.time_of_day >= 1900 or st.menu.active_menu or not st.player.water_left:
                break
            ok, msg = _exec_water(*args, tile)
            if ok:
                completed += 1
            elif msg == "unreachable_crop" and skips < 2:
                skips += 1
                last_err = msg
                continue
            else:
                last_err = msg
                break
    if completed == 0 and last_err:
        return False, f"{task}_partial_0:{last_err}"
    if skips > 0 or (last_err and completed < count):
        return completed > 0, f"{task}_partial_{completed}:{last_err}"
    return completed > 0, f"{task}_{completed}"


def _exec_forage_farm(client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int, max_items: int = 4) -> tuple[bool, str]:
    scope = ObservationScope.FARMING
    ep = f"solo_d{day}_forage"
    st, ok_f = _ensure_on_farm(client, journal, nav, run_id, day)
    if not ok_f:
        return False, "not_on_farm"
    picked = 0
    tried: set[tuple[int, int]] = set()
    for _ in range(max_items + 2):
        if picked >= max_items:
            break
        st = client.get_state_strict(scope)
        tiles = [t for t in _forage_tiles(st) if t not in tried]
        if not tiles:
            break
        tx, ty = tiles[0]
        tried.add((tx, ty))
        for d_from, (ax, ay) in ((0, (tx, ty + 1)), (2, (tx, ty - 1)), (1, (tx - 1, ty)), (3, (tx + 1, ty))):
            inb, okp = nav.is_passable(st, ax, ay)
            if not (inb and okp):
                continue
            st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (ax, ay), tol_px=6.0, max_steps=60)
            if not ok_w:
                continue
            _submit_and_step(client, AgentAction(action_type="face", params={"direction": d_from}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            st, _, _ = _submit_and_step(client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact_facing"), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            still = bool(st.map and any(o.tile_x == tx and o.tile_y == ty for o in st.map.interactables))
            if not still:
                picked += 1
            break
    return (picked > 0), f"foraged_{picked}"


def _exec_refill_can(client: Any, journal: RunJournal, nav: NavMemory, run_id: str, day: int) -> tuple[bool, str]:
    scope = ObservationScope.FARMING
    ep = f"solo_d{day}_refill"
    st, ok_f = _ensure_on_farm(client, journal, nav, run_id, day)
    if not ok_f or not st.map or not st.map.refill_tiles:
        return False, "no_refill_tile_visible"
    px, py = st.player.tile_x, st.player.tile_y
    waters = sorted(st.map.refill_tiles, key=lambda t: abs(t[0] - px) + abs(t[1] - py))
    before = st.player.water_left or 0
    for wx, wy in waters[:6]:
        for d_from, (ax, ay) in ((2, (wx, wy - 1)), (0, (wx, wy + 1)), (1, (wx - 1, wy)), (3, (wx + 1, wy))):
            inb, okp = nav.is_passable(st, ax, ay)
            if not (inb and okp):
                continue
            st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (ax, ay), tol_px=6.0, max_steps=80)
            if not ok_w:
                continue
            slot = next((i.slot for i in st.player.inventory if i.item_id == CAN_ID), None)
            if slot is None:
                return False, "no_watering_can"
            if st.player.current_tool_index != slot:
                _submit_and_step(client, AgentAction(action_type="select_slot", params={"slot": slot}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            _submit_and_step(client, AgentAction(action_type="face", params={"direction": d_from}), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            st, _, _ = _submit_and_step(client, AgentAction(action_type="use_tool", repeat_ticks=40), journal, run_id=run_id, episode=ep, day=day, scope=scope)
            after = st.player.water_left or 0
            if after > before:
                return True, f"refilled_{before}_to_{after}"
    return False, "refill_failed"


def _exec_ship_allowlist(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    ledger: DayLedger,
    run_id: str,
    day: int,
    seq_start: int,
    *,
    keep_fish: bool = False,
) -> tuple[bool, str, int]:
    """Explicit allowlist shipping: parsnip harvest + non-reserved fish only. Never ships tools/seeds/debris."""
    scope = ObservationScope.FARMING
    ep = f"solo_d{day}_ship"
    st, ok_f = _ensure_on_farm(client, journal, nav, run_id, day)
    if not ok_f or not st.farm or not st.farm.shipping_bin_location:
        return False, "not_on_farm_or_no_bin", seq_start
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
        return False, "unreachable_shipping_bin", seq_start
    st, _, _ = _submit_and_step(
        client, AgentAction(action_type="face", params={"direction": 0}),
        journal, run_id=run_id, episode=ep, day=day, scope=scope,
    )
    shipped = 0
    seq = seq_start
    for _ in range(12):
        st = client.get_state_strict(scope)
        slot = next(
            (
                i.slot for i in st.player.inventory
                if (i.item_id == PARSNIP_HARVEST)
                or (not keep_fish and _is_shippable_fish_or_trash(i))
            ),
            None,
        )
        if slot is None:
            break
        if st.player.current_tool_index != slot:
            st, _, _ = _submit_and_step(
                client, AgentAction(action_type="select_slot", params={"slot": slot}),
                journal, run_id=run_id, episode=ep, day=day, scope=scope,
            )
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
    return (shipped > 0), (f"shipped_{shipped}" if shipped > 0 else "nothing_shipped"), seq


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _start_monitor_thread(hub: MonitorState, port: int) -> None:
    import uvicorn
    app = create_monitor_app(hub)
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(cfg)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()


def _handle_monitor_controls(client: Any, hub: MonitorState | None) -> bool:
    """Honor pause, real manual takeover (resuming game for human control), and stop safely."""
    if hub is None:
        return False
    if hub.control_flags.get("stop"):
        raise RuntimeError("stopped_by_monitor")
    discarded = False
    if hub.control_flags.get("manual_override"):
        discarded = True
        st_on = client.get_state_strict(ObservationScope.MINIMAL)
        hub.takeover_receipts.append({"event": "manual_on_active", "tick": st_on.tick})
        client.resume()
        try:
            while hub.control_flags.get("manual_override"):
                if hub.control_flags.get("stop"):
                    raise RuntimeError("stopped_by_monitor")
                sleep(0.15)
        finally:
            client.pause()
            st_off = client.get_state_strict(ObservationScope.MINIMAL)
            hub.takeover_receipts.append({"event": "manual_off_resumed", "tick": st_off.tick})
    while hub.control_flags.get("paused") and not hub.control_flags.get("step_once"):
        if hub.control_flags.get("stop"):
            raise RuntimeError("stopped_by_monitor")
        if hub.control_flags.get("manual_override"):
            return True
        sleep(0.1)
    if hub.control_flags.get("step_once"):
        hub.control_flags["step_once"] = False
    return discarded


def play(
    client: Any,
    journal: RunJournal,
    days: int,
    guide: str,
    port: int,
    spring: bool,
    *,
    goal_override: str | None = None,
    keep_fish: bool = False,
    daily_limit: int = 32,
    hub: MonitorState | None = None,
    watch: bool = False,
    api_config: OpenAICompatConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    run = journal.run_dir.name
    decisions_path = journal.run_dir / "decisions.jsonl"
    nav, mem = NavMemory(), NaturalFarmState()
    ledger = DayLedger(root_id=run, branch="solo")
    history: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    control_stats: dict[str, Any] = {
        "single_option": 0,
        "work_or_sleep": 0,
        "multi_work_opportunities": 0,
        "multi_work_model_chosen": 0,
        "multi_work_non_sleep_when_fresh": 0,
        "early_sleep_with_work": 0,
        "multi_work_days": [],
        "timeouts_or_errors": 0,
    }
    last_payout = 0
    # Wait past Day 1 spawn settle so initial UpdateControlInput never misses the first move.
    _advance_and_read(client, 30, scope=ObservationScope.FARMING)
    if watch:
        client.set_mode("step", 1, 0)

    for day in range(1, days + 1):
        mem.reset_day()
        nav.blocked_edges.clear()
        nav.tile_penalties.clear()
        started = monotonic()
        yard_clears_today = 0
        fish_trips_today = 0
        shop_trip_today = False
        activities_today: list[str] = []
        time_by_task: dict[str, int] = {}
        seq = 1
        multi_work_this_day = False
        st0 = client.get_state_strict(ObservationScope.FARMING)
        cash_morn = st0.player.money
        seeds_morn = _count_item(st0, PARSNIP_SEED)
        weather_morn = st0.time.weather
        rain_morn = bool(st0.time.is_raining)

        for step in range(daily_limit):
            _handle_monitor_controls(client, hub)
            state = client.get_state_strict(ObservationScope.FARMING)
            if hub is not None:
                hub.latest_state = state.model_dump(mode="json")
            if (
                state.time.days_played != day
                or state.menu.active_menu
                or not state.metadata.get("admin_locked")
                or state.metadata.get("save_stage") != "ready"
            ):
                raise RuntimeError(
                    f"Unsafe decision boundary: {state.time.days_played}, "
                    f"{state.menu.active_menu}, {state.metadata.get('admin_locked')}, "
                    f"{state.metadata.get('save_stage')}"
                )
            if spring:
                obs, dry, ripe = spring_snapshot(
                    state, mem,
                    keep_fish=keep_fish,
                    yard_clears_today=yard_clears_today,
                    fish_trips_today=fish_trips_today,
                    shop_trip_today=shop_trip_today,
                    last_payout=last_payout,
                    activities_done_today=activities_today,
                )
                goal = goal_override or (
                    "像正常玩家一样过好每一天：先制定今日农活与外出安排，"
                    "充分利用开局种子与剩余时间体力；农活和出货后若时间还早（<18:00）体力充足，"
                    "积极安排钓鱼、采集、清障或合理购种，傍晚安全回家。"
                )
            else:
                obs, dry = snapshot(state, mem)
                ripe = []
                goal = goal_override or "本次只练习种好并照料3到4格防风草，完成后回家休息。"

            offers = candidates(obs, mem, spring=spring)
            category = classify_offers(offers)
            control_stats[category if category != "multi_work" else "multi_work_opportunities"] += 1
            if category == "multi_work":
                multi_work_this_day = True

            facts: list[str] = []
            if spring:
                facts.append(f"距离22:00还剩{obs['hours_left']}小时，体力{int(obs['energy'])}（{obs['energy_pct']}%）")
            if obs.get("gift"):
                facts.append("屋内有未打开的开局礼物")
            if obs["seeds"] > 0:
                facts.append(f"背包还有{obs['seeds']}包防风草种子")
            if obs["dry"] > 0 and not obs["rain"]:
                facts.append(f"晴天仍有{obs['dry']}格作物缺水")
            if obs.get("ripe", 0) > 0:
                facts.append(f"地里有{obs['ripe']}株成熟防风草")
            if obs.get("shippable_items"):
                facts.append(f"背包有待出货物品{obs['shippable_items']}（投箱后今天仍可继续活动）")
            if obs["rain"]:
                facts.append("今天下雨，露天作物无需浇水")
            if spring and obs["spring_day"] >= 2 and not obs.get("rod") and obs["clock"] < 1830:
                facts.append("尚未领取竹竿，春二起海边可领竿钓鱼")
            if spring and obs["clock"] >= 1700:
                facts.append("时间已过 17:00，注意预留回家与投箱时间")
            if spring and not obs.get("shop_open_today"):
                facts.append("今天周三，皮埃尔商店休息")
            if mem.zero_progress_streak >= 3:
                facts.append("连续三次任务未取得进展，先安全返家休息")
            request = {
                "goal": goal,
                "facts": facts,
                "now": {**obs, "gift": bool(obs["gift"])},
                "recent": history[-3:],
            }
            if monotonic() - started > 900:
                raise TimeoutError("Daily pilot budget")
            try:
                if api_config is not None:
                    result = choose_openai_compat(request, offers, guide, config=api_config)
                else:
                    result = choose_local_with_retry(request, offers, guide, port=port, timeout=20, retries=1)
            except Exception as exc:
                control_stats["timeouts_or_errors"] += 1
                _append_jsonl(decisions_path, {
                    "run_id": run, "day": day, "step": step, "tick_before": state.tick,
                    "offers": offers, "category": category, "error": repr(exc),
                })
                raise

            if _handle_monitor_controls(client, hub):
                continue

            task = result["choice"]["task"]
            is_fresh = obs["clock"] < 1700 and obs["energy"] >= 50
            if category == "multi_work":
                control_stats["multi_work_model_chosen"] += 1
                if is_fresh and task != "return_sleep":
                    control_stats["multi_work_non_sleep_when_fresh"] += 1
                elif is_fresh and task == "return_sleep":
                    control_stats["early_sleep_with_work"] += 1

            _append_jsonl(decisions_path, {
                "run_id": run, "day": day, "step": step, "tick_before": state.tick,
                "task": task, "note": result["choice"]["note"],
                "offers": offers, "category": category,
                "seconds": result.get("seconds"), "attempts": result.get("attempts", 1),
                "usage": result.get("usage"), "request": request,
            })
            print(f"D{day}.{step} [{obs['clock']}] [{category}] {task} | {result['choice']['note']}", flush=True)

            fresh = client.get_state_strict(ObservationScope.FARMING)
            if fresh.tick != state.tick or not fresh.metadata.get("admin_locked") or fresh.menu.active_menu:
                raise RuntimeError("Stale choice or lost isolation")

            args = (client, journal, nav, run, day)
            t0 = monotonic()
            clock_b = fresh.time.time_of_day
            meta: dict[str, Any] = {}
            if task == "claim_gift":
                ok, msg = _exec_claim_gift(client, journal, nav, mem, run, day, obs["gift"])
                if ok:
                    _advance_and_read(client, 120, scope=ObservationScope.FARMING)
                    _dismiss_dialogue_if_open(client, journal, run, day, "solo_gift")
            elif task == "clear":
                yard_clears_today += 1
                outside, reached = _ensure_on_farm(*args)
                if not reached or not outside.farm or not outside.farm.farmhouse_entry:
                    ok, msg = False, "cannot_inspect_yard"
                else:
                    before_d = count_front_yard_debris(outside, extended=True)
                    cleared = clear_front_yard_band(*args, max_clears=10, extended=True)
                    st_after_c = client.get_state_strict(ObservationScope.FARMING)
                    after_d = count_front_yard_debris(st_after_c, extended=True)
                    hx, hy = outside.farm.farmhouse_entry
                    _, porch_ok = walk_to_tile(client, journal, nav, run, "solo_porch", day, (hx, hy + 2))
                    ok = (cleared > 0) or (after_d == 0)
                    msg = f"cleared_{cleared}_debris_{before_d}_to_{after_d}_porch_{porch_ok}"
                    meta = {"cleared": cleared, "debris_before": before_d, "debris_after": after_d, "porch_ok": porch_ok}
            elif task == "forage":
                ok, msg = _exec_forage_farm(*args, max_items=4)
            elif task == "refill_can":
                ok, msg = _exec_refill_can(*args)
            elif task == "harvest":
                got = 0
                for tile in ripe:
                    ok_h, _ = _exec_harvest(*args, tile)
                    if ok_h:
                        got += 1
                ok = got > 0
                msg = f"harvested_{got}_of_{len(ripe)}"
                meta = {"harvested": got, "ripe_before": len(ripe)}
            elif task == "ship":
                ok, msg, seq = _exec_ship_allowlist(client, journal, nav, ledger, run, day, seq, keep_fish=keep_fish)
            elif task in ("buy_1", "buy_2", "buy_4"):
                qty = dict(BUY_OFFERS)[task]
                shop_trip_today = True
                ok, msg, seq = _exec_buy_and_plant(client, journal, nav, ledger, run, day, qty, seq)
                meta = {"requested_qty": qty}
            elif task == "fish":
                fish_trips_today += 1
                had_rod_before = _find_rod_slot(fresh) is not None
                ok, msg, caught = _exec_fish(*args, max_casts=4)
                ret_st, ret_ok = _ensure_on_farm(*args)
                if not ret_ok:
                    raise RuntimeError(f"Cannot return from fishing: {msg}")
                meta = {
                    "trip_num": fish_trips_today,
                    "had_rod_before": had_rod_before,
                    "had_rod_after": _find_rod_slot(ret_st) is not None,
                    "first_catch_protected": (not had_rod_before),
                    "caught": caught,
                }
            elif spring and task in ("plant", "water"):
                ok, msg = farm_batch(args, mem, task, dry, 5)
            elif task == "plant":
                ok, msg = _exec_plant_one(client, journal, nav, mem, run, day, 4)
            elif task == "water":
                ok, msg = _exec_water(*args, dry[0])
            elif task == "return_sleep":
                _, home = enter_farmhouse_nav(*args)
                if not home:
                    raise RuntimeError("return_house_failed")
                night = SleepNightSkill(journal, run, wait_batch_ticks=5).run(client, episode=f"solo_d{day}")
                ok = bool(night["ok"])
                msg = "slept" if ok else str(night.get("verify", night.get("reason")))
                payout_today = 0
                if ok:
                    ship_menu = next((m for m in (night.get("menus_handled") or []) if m.get("menu") == "ShippingMenu"), None)
                    if ship_menu and len(ship_menu.get("totals") or []) > 5:
                        payout_today = int(ship_menu["totals"][5])
                        items_out = [
                            [str(it.get("item_id", "")), int(it.get("quality", 0)), int(it.get("quantity", 0))]
                            for it in (ship_menu.get("items") or [])
                            if it.get("item_id") and int(it.get("quantity", 0)) > 0
                        ]
                        ledger.record_event({
                            "event_id": f"{run}_d{day}_payout_1",
                            "day": day, "seq": 99, "kind": "shipping_payout",
                            "cash_delta": payout_today, "items_in": [], "items_out": items_out,
                            "evidence_tick": ship_menu.get("tick"),
                        })
                meta = {"payout": payout_today}
                last_payout = payout_today
            else:
                raise ValueError(task)

            end = client.get_state_strict(ObservationScope.FARMING)
            after, _ = snapshot(end, mem)
            dt_min = max(0, game_clock_minutes(end.time.time_of_day) - game_clock_minutes(clock_b)) if task != "return_sleep" else 0
            if task != "return_sleep":
                time_by_task[task] = time_by_task.get(task, 0) + dt_min
                activities_today.append(task)
            history.append({"day": day, "task": task, "ok": ok, "message": msg})
            rec = {
                "run_id": run, "day": day, "step": step, "kind": task, "category": category,
                "ok": ok, "msg": msg, "meta": meta,
                "observed_ticks": end.tick - state.tick, "wall_s": round(monotonic() - t0, 3),
                "game_minutes": dt_min,
                "cash_delta": end.player.money - state.player.money,
                "request": request, "offers": offers, "after": after, **result,
            }
            journal.append_option(rec)
            if hub is not None:
                hub.recent_options.append(rec)

            if task == "return_sleep":
                rec_cash = ledger.reconcile_day(day=day, cash_morning=cash_morn, cash_next_morning=end.player.money)
                if multi_work_this_day:
                    control_stats["multi_work_days"].append(day)
                active_dir = journal.run_dir / "saves/active"
                if spring and active_dir.exists() and end.time.days_played == day + 1:
                    sub = next((p for p in active_dir.iterdir() if p.is_dir()), None)
                    if sub is not None:
                        snap_dir = journal.run_dir / "snapshots" / f"day_{end.time.days_played}"
                        snap_dir.parent.mkdir(parents=True, exist_ok=True)
                        if not snap_dir.exists():
                            shutil.copytree(sub, snap_dir)
                passed = (
                    (ok and end.time.days_played == day + 1 and mem.gift_claimed and rec_cash["e_d"] == 0)
                    if spring
                    else (
                        ok and end.time.days_played == day + 1 and mem.gift_claimed
                        and obs["dry"] == 0 and after["planted"] == obs["planted"] >= 3
                        and after["seeds"] + after["planted"] == 15
                        and after["cash"] == obs["cash"] == 500
                    )
                )
                summary = {
                    "day": day,
                    "weather": weather_morn,
                    "rain": rain_morn,
                    "passed": passed,
                    "sleep_clock": obs["clock"],
                    "active_minutes": max(0, game_clock_minutes(obs["clock"]) - 360),
                    "time_by_task": time_by_task,
                    "unique_tasks": sorted(set(activities_today)),
                    "seeds_morning": seeds_morn,
                    "dry_before_sleep": obs["dry"],
                    "planted_before_sleep": obs["planted"],
                    "seeds_before_sleep": obs["seeds"],
                    "yard_clears_today": yard_clears_today,
                    "fish_trips_today": fish_trips_today,
                    "shop_trip_today": shop_trip_today,
                    "payout": last_payout,
                    "e_d": rec_cash["e_d"],
                    "ledger": rec_cash,
                    "before": obs,
                    "morning": after,
                }
                summaries.append(summary)
                if hub is not None:
                    hub.daily_status = summary
                if not passed and (not spring or not ok or end.time.days_played != day + 1 or rec_cash["e_d"] != 0):
                    return summaries, control_stats
                break
            if ok:
                mem.record_progress()
            else:
                mem.record_failure(task)
        else:
            raise RuntimeError("Daily decision limit")
    return summaries, control_stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=17863)
    parser.add_argument("--days", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--mode", choices=("spring", "lesson"), default="spring")
    parser.add_argument("--goal", type=str, default=None)
    parser.add_argument("--keep-fish", action="store_true")
    parser.add_argument("--daily-limit", type=int, default=32)
    parser.add_argument("--monitor-port", type=int, default=None)
    parser.add_argument("--watch", action="store_true", help="Keep drawing frames smoothly without skip-draw.")
    parser.add_argument("--api-config", type=Path, default=None, help="Optional explicit opt-in OpenAI-compatible JSON config.")
    args = parser.parse_args()
    spring = args.mode == "spring"
    api_cfg: OpenAICompatConfig | None = None
    if args.api_config is not None:
        api_cfg = OpenAICompatConfig.model_validate_json(args.api_config.read_text(encoding="utf-8"))
        if not api_cfg.authorized:
            raise PermissionError("API config exists but authorized=false; refusing external call.")
    folder = RUNS / strftime(("C01c" if spring else "C01a") + "_dev_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    journal = RunJournal(folder)
    guide = ROOT / "configs/spring_start.md"
    files = [guide, Path(__file__).resolve(), ROOT / "src/stardeep/agent/solo.py", ROOT / "scripts/d16_shop_live.py"]
    journal.write_manifest({
        "run_id": folder.name,
        "git_head": _git_head(),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "code_hashes": _code_hashes() | week_hashes() | {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files},
    })
    hub: MonitorState | None = None
    if args.monitor_port is not None:
        hub = MonitorState()
        _start_monitor_thread(hub, args.monitor_port)
    result: dict[str, Any] = {"ok": False}
    try:
        with isolated_session(folder, farmer_name="Solo", farm_name="SoloLab", local_map_radius=24) as (client, _, lock):
            if not lock["tested"] or not lock["agent_action_rejected"]:
                raise RuntimeError("Missing admin negative control")
            rows, ctrl = play(
                client, journal, args.days, guide.read_text(encoding="utf-8"), args.port, spring,
                goal_override=args.goal,
                keep_fish=args.keep_fish,
                daily_limit=args.daily_limit,
                hub=hub,
                watch=args.watch,
                api_config=api_cfg,
            )
        actions_path = folder / "actions.jsonl"
        result["days"] = rows
        result["control_stats"] = ctrl
        result["movement_quality"] = {
            "plant": _movement_episode_stats(actions_path, "d15_d1_plant_"),
            "water": _movement_episode_stats(actions_path, "d15_d2_water_"),
            "sleep": _movement_episode_stats(actions_path, "solo_d"),
            "house_entry": _movement_episode_stats(actions_path, "d15_d1_enter_house"),
        }
        result["ok"] = (
            len(rows) == args.days
            and all(r["passed"] for r in rows)
            and not (folder / "shutdown_warning.json").exists()
        )
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

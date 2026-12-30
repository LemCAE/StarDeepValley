"""D16 cross-map observation-driven travel over observed warps and doors (zero teleport)."""

from __future__ import annotations

from typing import Any

from stardeep.agent.farm_nav import NavMemory, bfs_next_dir_mem, clear_blocking_debris_ahead, walk_to_tile
from stardeep.protocol import ActionLevel, AgentAction, GameState, ObservationScope
from stardeep.recording.day_ledger import RunJournal
from stardeep.skills.daily import _advance_and_read, _submit_and_step


def wait_until_location_ready(
    client: Any,
    expected_loc: str | None = None,
    *,
    scope: ObservationScope = ObservationScope.FARMING,
    max_polls: int = 40,
) -> GameState:
    st = client.get_state_strict(scope)
    for _ in range(max_polls):
        loc_ok = (expected_loc is None) or (st.player.location == expected_loc)
        if loc_ok and st.metadata.get("world_ready") and st.metadata.get("save_stage") == "ready" and not st.metadata.get("fade_to_black") and (st.player.can_move or st.event.in_event or st.menu.active_menu is not None):
            return st
        st, _ = _advance_and_read(client, 4, scope=scope)
    return st


def _move_and_step(
    client: Any,
    journal: RunJournal,
    run_id: str,
    episode: str,
    day: int,
    direction: int,
    ticks: int,
    *,
    scope: ObservationScope,
    fast_event_step: bool = True,
    suppress_draw: bool = True,
) -> GameState:
    """Execute one move action; uses C# step_until_event when available for ~10x faster travel."""
    fn = getattr(client, "step_until_event", None)
    if fast_event_step and callable(fn):
        before = client.get_state_strict(scope)
        act = AgentAction(action_type="move", params={"direction": direction}, repeat_ticks=ticks)
        res = client.submit_action(act)
        if not res.ok:
            return before
        ev = fn(
            max_ticks=max(1, ticks),
            stop_on=["location_changed", "fade_to_black", "event_up", "menu_open", "stalled"],
            scope=scope,
            include_state=True,
            suppress_draw=suppress_draw,
        )
        after = ev["state"]
        journal.append_action({
            "run_id": run_id, "episode": episode, "day": day,
            "action_id": act.action_id, "action_type": "move",
            "params": act.params, "repeat_ticks": ticks,
            "ok": True, "error_code": None,
            "message": f"ev:{ev.get('stop_reason')}",
            "wall_ms": float(ev.get("wall_ms") or 0.0),
            "before": {"location": before.player.location, "tile": [before.player.tile_x, before.player.tile_y], "pos": [round(before.player.x, 1), round(before.player.y, 1)], "time_of_day": before.time.time_of_day, "tick": before.tick},
            "after": {"location": after.player.location, "tile": [after.player.tile_x, after.player.tile_y], "pos": [round(after.player.x, 1), round(after.player.y, 1)], "time_of_day": after.time.time_of_day, "tick": after.tick, "fade_to_black": bool(after.metadata.get("fade_to_black"))},
            "step_info": {"before_tick": before.tick, "requested_ticks": ticks, "observed_tick": after.tick, "stop_reason": ev.get("stop_reason"), "del_ms": ev.get("del_ms"), "before_ms": ev.get("before_ms"), "check_ms": ev.get("check_ms")},
            "events": [],
        })
        return after
    st, _, _ = _submit_and_step(
        client,
        AgentAction(action_type="move", params={"direction": direction}, repeat_ticks=ticks),
        journal, run_id=run_id, episode=episode, day=day, scope=scope,
    )
    return st


def _single_step_ticks(px: float, py: float, gx: int, gy: int, direction: int, run_len: int) -> int:
    """Compute exact tick budget so n==1 turns never overshoot a tile center (fixes BusStop ping-pong)."""
    if direction == 1:
        rem_px = max(0.0, 64.0 * gx - px)
    elif direction == 3:
        rem_px = max(0.0, px - 64.0 * gx)
    elif direction == 2:
        rem_px = max(0.0, (64.0 * gy + 16.0) - py)
    else:
        rem_px = max(0.0, py - (64.0 * gy + 16.0))

    if run_len <= 1:
        # Clamp strictly to remaining distance along the active axis so we land ON the turn tile.
        if rem_px <= 6.0:
            return 2
        return min(12, max(1, int(round(rem_px / 5.28))))
    return min(48, max(4, int(round(min(12 * run_len, max(rem_px, 12.0)) / 1.0))))


def walk_toward_coarse(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    episode: str,
    day: int,
    goal_tile: tuple[int, int],
    *,
    scope: ObservationScope = ObservationScope.FARMING,
    max_steps: int = 120,
    expected_loc: str | None = None,
    stop_on_event: bool = True,
) -> tuple[GameState, bool]:
    """Walk toward goal_tile using full-map clearance-weighted A* + exact turn clamping + event batching."""
    st = client.get_state_strict(scope)
    nav.ensure_full_map(client, st)
    cur_loc = expected_loc or st.player.location
    gx, gy = goal_tile
    stalls = 0
    replans = 0
    last_px = (st.player.x, st.player.y)
    recent_tiles: list[tuple[int, int]] = []

    for _ in range(max_steps):
        if st.player.location != cur_loc:
            return st, False
        if st.metadata.get("fade_to_black"):
            return st, True
        if stop_on_event and st.event.in_event:
            return st, True
        if st.menu.active_menu is not None:
            return st, False
        pos = (st.player.tile_x, st.player.tile_y)
        if pos == goal_tile:
            return st, True
        recent_tiles.append(pos)
        if len(recent_tiles) > 6:
            recent_tiles.pop(0)
        dx = gx - pos[0]
        dy = gy - pos[1]

        in_full = cur_loc in nav.full_maps
        m = st.map
        in_window = bool(
            m and m.origin_x <= gx < m.origin_x + m.width and m.origin_y <= gy < m.origin_y + m.height
        )
        if in_full or in_window:
            step = bfs_next_dir_mem(st, {goal_tile}, nav, allow_goal_blocked=True)
            if step is not None:
                d, n = step
                ddx, ddy, _ = ((0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3))[d]
                turn_x, turn_y = pos[0] + ddx * n, pos[1] + ddy * n
                ticks = _single_step_ticks(st.player.x, st.player.y, turn_x, turn_y, d, n)
            else:
                d, ticks = ((1 if dx > 0 else 3) if abs(dx) >= abs(dy) else (2 if dy > 0 else 0)), 6
        else:
            if m and m.width > 0 and m.height > 0:
                tx = max(m.origin_x + 1, min(m.origin_x + m.width - 2, gx))
                ty = max(m.origin_y + 1, min(m.origin_y + m.height - 2, gy))
                step = bfs_next_dir_mem(st, {(tx, ty)}, nav, allow_goal_blocked=True)
                if step is not None:
                    d, n = step
                    ddx, ddy, _ = ((0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3))[d]
                    turn_x, turn_y = pos[0] + ddx * n, pos[1] + ddy * n
                    ticks = _single_step_ticks(st.player.x, st.player.y, turn_x, turn_y, d, n)
                else:
                    d, ticks = ((1 if dx > 0 else 3) if abs(dx) >= abs(dy) else (2 if dy > 0 else 0)), 8
            else:
                d, ticks = ((1 if dx > 0 else 3) if abs(dx) >= abs(dy) else (2 if dy > 0 else 0)), 8

        # Break 2-tile ping-pong oscillation immediately by halving move duration.
        if len(recent_tiles) >= 4 and recent_tiles[-1] == recent_tiles[-3] and recent_tiles[-2] == recent_tiles[-4]:
            ticks = max(1, ticks // 2)

        st = _move_and_step(client, journal, run_id, episode, day, d, ticks, scope=scope)
        if st.player.location != cur_loc:
            return st, False
        if st.metadata.get("fade_to_black"):
            return st, True
        if stop_on_event and st.event.in_event:
            return st, True
        cur_px = (st.player.x, st.player.y)
        move_dx = cur_px[0] - last_px[0]
        move_dy = cur_px[1] - last_px[1]
        axis_prog = (-move_dy if d == 0 else move_dy if d == 2 else move_dx if d == 1 else -move_dx)
        perp_slide = (abs(move_dx) if d in (0, 2) else abs(move_dy))
        if axis_prog < 0.5 and perp_slide >= 1.5:
            st = _move_and_step(client, journal, run_id, episode, day, d, 10, scope=scope)
            cur_px = (st.player.x, st.player.y)
            move_dx = cur_px[0] - last_px[0]
            move_dy = cur_px[1] - last_px[1]
            axis_prog = (-move_dy if d == 0 else move_dy if d == 2 else move_dx if d == 1 else -move_dx)
        if axis_prog < 0.5:
            stalls += 1
            if stalls >= 2:
                st, cleared = clear_blocking_debris_ahead(client, journal, nav, run_id, episode, day, st, d, scope=scope)
                if cleared:
                    stalls = 0
                    recent_tiles.clear()
                    last_px = (st.player.x, st.player.y)
                    continue
                ddx, ddy, _ = ((0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3))[d]
                nav.mark_blocked_edge(cur_loc, pos, (pos[0] + ddx, pos[1] + ddy))
                alt = nav.pick_clear_sidestep(st, d)
                if alt is None:
                    return st, False
                st = _move_and_step(client, journal, run_id, episode, day, alt, 10, scope=scope)
                stalls = 0
                replans += 1
                if replans >= 18:
                    return st, False
        else:
            stalls = 0
        last_px = cur_px
    return st, False


def _pick_warp_cluster_and_direction(
    warps: list[dict[str, Any]],
    px: int,
    py: int,
    *,
    map_width: int | None = None,
    map_height: int | None = None,
) -> tuple[tuple[int, int], tuple[int, int], int]:
    """Pick the center tile of the nearest warp cluster, an inward staging tile, and outward direction.

    Avoiding edge tiles prevents brushing bridge railings/trees (e.g. Town->Beach x=53..55, y=110).
    """
    pts = [(int(w["x"]), int(w["y"])) for w in warps]
    pts.sort(key=lambda t: abs(t[0] - px) + abs(t[1] - py))
    seed = pts[0]

    # Grow connected cluster around the nearest warp tile (Chebyshev distance <= 2 along same axis).
    horizontal_strip = [t for t in pts if t[1] == seed[1]]
    vertical_strip = [t for t in pts if t[0] == seed[0]]

    def _contiguous(items: list[tuple[int, int]], axis: int) -> list[tuple[int, int]]:
        items_s = sorted(set(items), key=lambda t: t[axis])
        idx = items_s.index(seed)
        lo = hi = idx
        while lo > 0 and items_s[lo][axis] - items_s[lo - 1][axis] <= 1:
            lo -= 1
        while hi + 1 < len(items_s) and items_s[hi + 1][axis] - items_s[hi][axis] <= 1:
            hi += 1
        return items_s[lo : hi + 1]

    h_clust = _contiguous(horizontal_strip, 0)
    v_clust = _contiguous(vertical_strip, 1)
    if len(h_clust) >= len(v_clust) and len(h_clust) > 1:
        wx, wy = h_clust[len(h_clust) // 2]
        # Horizontal strip => vertical exit (north=0 or south=2)
        if map_height and wy >= map_height - 3:
            out_dir = 2
        elif wy <= 2:
            out_dir = 0
        else:
            out_dir = 2 if wy >= py else 0
    elif len(v_clust) > 1:
        wx, wy = v_clust[len(v_clust) // 2]
        # Vertical strip => horizontal exit (east=1 or west=3)
        if map_width and wx >= map_width - 3:
            out_dir = 1
        elif wx <= 2:
            out_dir = 3
        else:
            out_dir = 1 if wx >= px else 3
    else:
        wx, wy = seed
        dx, dy = wx - px, wy - py
        out_dir = (1 if dx > 0 else 3) if abs(dx) >= abs(dy) else (2 if dy > 0 else 0)

    ddx, ddy = ((0, -1), (1, 0), (0, 1), (-1, 0))[out_dir]
    # Stage 1 tile inward from the warp boundary so we align perpendicular axis cleanly first.
    staging = (wx - ddx, wy - ddy)
    return (wx, wy), staging, out_dir


def traverse_warp(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    day: int,
    target_map: str,
    *,
    scope: ObservationScope = ObservationScope.FARMING,
    max_steps: int = 160,
    stop_on_event: bool = True,
) -> tuple[GameState, bool]:
    """Walk to the center of the nearest warp strip, align, then push monotonically outward."""
    ep = f"travel_{target_map}"
    st = client.get_state_strict(scope)
    if st.player.location == target_map:
        return st, True
    if not st.map:
        return st, False
    warps = [w for w in st.map.warps if w.get("target_name") == target_map]
    if not warps:
        return st, False
    px, py = st.player.tile_x, st.player.tile_y
    (wx, wy), staging, out_dir = _pick_warp_cluster_and_direction(
        warps, px, py,
        map_width=getattr(st.map, "location_width", None),
        map_height=getattr(st.map, "location_height", None),
    )
    src_loc = st.player.location

    # Phase 1: walk to inward staging tile (never overshoot the warp line while steering).
    st, _ = walk_toward_coarse(
        client, journal, nav, run_id, ep, day, staging,
        scope=scope, max_steps=max_steps, expected_loc=src_loc, stop_on_event=stop_on_event,
    )
    if stop_on_event and st.event.in_event:
        return st, True
    if st.player.location == target_map or st.metadata.get("fade_to_black"):
        return wait_until_location_ready(client, target_map, scope=scope), True
    # Only run fine alignment / outward push if Phase 1 actually arrived near the warp strip.
    if st.player.location != src_loc or abs(st.player.tile_x - wx) + abs(st.player.tile_y - wy) > 4:
        return st, False

    # Phase 2: align perpendicular axis to the center warp tile (horizontal for N/S warps, vertical for E/W warps).
    is_vertical_exit = out_dir in (0, 2)
    target_px = 64.0 * wx if is_vertical_exit else 64.0 * wy
    for _ in range(12):
        if st.player.location == target_map or st.metadata.get("fade_to_black"):
            return wait_until_location_ready(client, target_map, scope=scope), True
        if stop_on_event and st.event.in_event:
            return st, True
        cur_px = st.player.x if is_vertical_exit else st.player.y
        diff = target_px - cur_px
        if abs(diff) <= 4.0:
            break
        align_d = (1 if diff > 0 else 3) if is_vertical_exit else (2 if diff > 0 else 0)
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="move", params={"direction": align_d}, repeat_ticks=min(6, max(1, int(abs(diff) / 5)))),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )

    # Phase 3: monotonic outward push into the warp trigger — NEVER reverse on the exit axis.
    for _ in range(20):
        if st.player.location == target_map or st.metadata.get("fade_to_black"):
            return wait_until_location_ready(client, target_map, scope=scope), True
        if stop_on_event and st.event.in_event:
            return st, True
        if st.player.location != src_loc:
            return wait_until_location_ready(client, st.player.location, scope=scope), (st.player.location == target_map)
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="move", params={"direction": out_dir}, repeat_ticks=6),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
    if st.player.location == target_map or st.metadata.get("fade_to_black"):
        return wait_until_location_ready(client, target_map, scope=scope), True
    return st, False


def enter_door(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    day: int,
    target_map: str,
    *,
    scope: ObservationScope = ObservationScope.FARMING,
) -> tuple[GameState, bool]:
    """Walk directly south of an observed door leading to target_map and interact/step in."""
    ep = f"door_{target_map}"
    st = client.get_state_strict(scope)
    if st.player.location == target_map:
        return st, True
    if not st.map:
        return st, False
    doors = [d for d in st.map.doors if d.get("target") == target_map]
    if not doors:
        return st, False
    dx, dy = int(doors[0]["x"]), int(doors[0]["y"])
    src_loc = st.player.location
    st, _ = walk_toward_coarse(
        client, journal, nav, run_id, ep, day, (dx, dy + 1),
        scope=scope, max_steps=160, expected_loc=src_loc,
    )
    # Center horizontally on door tile before interacting/pushing up
    door_px = 64.0 * dx
    for _ in range(12):
        if st.player.location == target_map:
            return wait_until_location_ready(client, target_map, scope=scope), True
        if st.menu.active_menu is not None:
            return st, False  # Closed-shop dialogue!
        if abs(st.player.x - door_px) > 3.0:
            step_d = 1 if st.player.x < door_px else 3
            st, _, _ = _submit_and_step(
                client, AgentAction(action_type="move", params={"direction": step_d}, repeat_ticks=1),
                journal, run_id=run_id, episode=ep, day=day, scope=scope,
            )
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="face", params={"direction": 0}),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        st, _, _ = _submit_and_step(
            client, AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact_facing"),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
        if st.player.location == target_map:
            return wait_until_location_ready(client, target_map, scope=scope), True
        if st.menu.active_menu is not None:
            return st, False
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="move", params={"direction": 0}, repeat_ticks=6),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
    return st, (st.player.location == target_map)

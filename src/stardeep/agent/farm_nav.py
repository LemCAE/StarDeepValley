"""Observation-driven Farm/FarmHouse navigation with dynamic blocked-edge memory (D15)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
from typing import Any

from stardeep.protocol import AgentAction, GameState, ObservationScope
from stardeep.recording.day_ledger import RunJournal
from stardeep.skills.daily import _advance_and_read, _submit_and_step

_DIRS = ((0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3))  # dx, dy, SDV facing


@dataclass
class NavMemory:
    """Caches full static maps per non-procedural location and remembers empirical collisions."""

    blocked_edges: set[tuple[str, tuple[int, int], tuple[int, int]]] = field(default_factory=set)
    blocked_tiles: set[tuple[str, tuple[int, int]]] = field(default_factory=set)
    tile_penalties: dict[tuple[str, tuple[int, int]], float] = field(default_factory=dict)
    full_maps: dict[str, dict[str, Any]] = field(default_factory=dict)
    max_return_minutes: int = 120  # conservative initial estimate before first return

    def mark_blocked_edge(self, location: str, src: tuple[int, int], dst: tuple[int, int]) -> None:
        self.blocked_edges.add((location, src, dst))
        self.tile_penalties[(location, dst)] = self.tile_penalties.get((location, dst), 0.0) + 4.0

    def is_edge_blocked(self, location: str, src: tuple[int, int], dst: tuple[int, int]) -> bool:
        return (location, src, dst) in self.blocked_edges or (location, dst) in self.blocked_tiles

    def invalidate_full_map(self, loc: str | None = None) -> None:
        """Invalidate cached passability snapshot (which contains dynamic obstacles captured at load time)."""
        if loc is None:
            self.full_maps.clear()
        else:
            self.full_maps.pop(loc, None)

    def ensure_full_map(self, client: Any, state: GameState) -> None:
        loc = state.player.location
        if not loc or loc in self.full_maps:
            return
        fn = getattr(client, "get_full_map", None)
        if not callable(fn):
            return
        try:
            data = fn()
            if data and data.get("available") and data.get("passable_bits"):
                self.full_maps[loc] = {
                    "width": int(data["width"]),
                    "height": int(data["height"]),
                    "bits": str(data["passable_bits"]),
                    "warps": list(data.get("warps") or []),
                    "doors": list(data.get("doors") or []),
                    "captured_day": state.time.days_played,
                    "includes_dynamic_obstacles": True,
                }
        except Exception:
            # Fall back to local observation window silently if endpoint unavailable (e.g. mocks).
            pass

    def is_passable(self, state: GameState, x: int, y: int) -> tuple[bool, bool]:
        """Return (in_bounds, passable), preferring live local grid over cached full map."""
        m = state.map
        if m:
            u, v = x - m.origin_x, y - m.origin_y
            if 0 <= u < m.width and 0 <= v < m.height:
                return True, bool(m.passable_grid[v][u])
        fm = self.full_maps.get(state.player.location)
        if fm:
            w, h = fm["width"], fm["height"]
            if 0 <= x < w and 0 <= y < h:
                return True, fm["bits"][y * w + x] == "1"
        return False, False

    def clearance_penalty(self, state: GameState, x: int, y: int) -> float:
        """Mild cost for hugging impassable tiles (pushes routes to center of roads & bridges)."""
        pen = self.tile_penalties.get((state.player.location, (x, y)), 0.0)
        cardinal_blocked = False
        for dx, dy, _ in _DIRS:
            in_b, ok = self.is_passable(state, x + dx, y + dy)
            if in_b and not ok:
                cardinal_blocked = True
                break
        if cardinal_blocked:
            pen += 0.65
        else:
            for dx in (-1, 1):
                for dy in (-1, 1):
                    in_b, ok = self.is_passable(state, x + dx, y + dy)
                    if in_b and not ok:
                        pen += 0.25
                        return pen
        return pen

    def pick_clear_sidestep(self, state: GameState, blocked_dir: int) -> int | None:
        """Choose the best perpendicular (or retreat) direction that is actually passable."""
        pos = (state.player.tile_x, state.player.tile_y)
        loc = state.player.location
        # Prefer orthogonal escapes over straight retreat so we actually clear the obstacle.
        orth = [(blocked_dir + 1) % 4, (blocked_dir + 3) % 4]
        retreat = (blocked_dir + 2) % 4
        for group in (orth, [retreat]):
            scored: list[tuple[float, int]] = []
            for d in group:
                ddx, ddy, _ = _DIRS[d]
                nx, ny = pos[0] + ddx, pos[1] + ddy
                in_b, ok = self.is_passable(state, nx, ny)
                if in_b and ok and not self.is_edge_blocked(loc, pos, (nx, ny)):
                    scored.append((self.clearance_penalty(state, nx, ny), d))
            if scored:
                # Tie-break toward north (dir=0) so farm sidesteps favor open farmhouse porch highway over y=20 debris.
                scored.sort(key=lambda item: (item[0], 0 if item[1] == 0 else 1))
                return scored[0][1]
        return None

    def update_return_time(self, elapsed_game_minutes: int) -> None:
        if elapsed_game_minutes > 0:
            self.max_return_minutes = max(self.max_return_minutes, elapsed_game_minutes)


def astar_next_dir_mem(
    state: GameState,
    goals: set[tuple[int, int]],
    nav: NavMemory,
    *,
    allow_goal_blocked: bool = True,
    max_expansions: int = 8000,
) -> tuple[int, int] | None:
    """Clearance-weighted A* over cached full map overlaid with live local passable_grid."""
    if not goals or (not state.map and state.player.location not in nav.full_maps):
        return None
    loc = state.player.location
    start = (state.player.tile_x, state.player.tile_y)
    if start in goals:
        return None

    goal_list = list(goals)

    def _h(x: int, y: int) -> int:
        return min(abs(x - gx) + abs(y - gy) for gx, gy in goal_list)

    pq: list[tuple[float, float, int, int]] = [(float(_h(*start)), 0.0, start[0], start[1])]
    g_best: dict[tuple[int, int], float] = {start: 0.0}
    prev: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    reached: tuple[int, int] | None = None
    expanded = 0

    while pq and expanded < max_expansions:
        _, g, x, y = heapq.heappop(pq)
        if g > g_best.get((x, y), float("inf")) + 1e-9:
            continue
        if (x, y) in goals:
            reached = (x, y)
            break
        expanded += 1
        for dx, dy, d in _DIRS:
            nx, ny = x + dx, y + dy
            in_b, ok = nav.is_passable(state, nx, ny)
            if not in_b:
                continue
            is_goal = (nx, ny) in goals
            if nav.is_edge_blocked(loc, (x, y), (nx, ny)) and not is_goal:
                continue
            if not ok and not (allow_goal_blocked and is_goal):
                continue
            step_cost = 1.0 if is_goal else (1.0 + nav.clearance_penalty(state, nx, ny))
            ng = g + step_cost
            if ng + 1e-9 < g_best.get((nx, ny), float("inf")):
                g_best[(nx, ny)] = ng
                prev[(nx, ny)] = ((x, y), d)
                heapq.heappush(pq, (ng + _h(nx, ny), ng, nx, ny))

    if reached is None:
        return None
    dirs: list[int] = []
    cur = reached
    while cur != start:
        p, d = prev[cur]
        dirs.append(d)
        cur = p
    dirs.reverse()
    if not dirs:
        return None
    first = dirs[0]
    run = 1
    while run < len(dirs) and dirs[run] == first:
        run += 1
    return first, run


def bfs_next_dir_mem(
    state: GameState,
    goals: set[tuple[int, int]],
    nav: NavMemory,
    *,
    allow_goal_blocked: bool = True,
) -> tuple[int, int] | None:
    """Backward-compatible entry point using clearance-weighted A* + full-map cache."""
    return astar_next_dir_mem(state, goals, nav, allow_goal_blocked=allow_goal_blocked)


def _tool_for_debris(name: str, object_id: str) -> tuple[str | None, int, float]:
    """Return (tool_keyword, swing_ticks, min_stamina) for Farm debris, or (None, 0, 0).

    Verified SDV 1.6 IDs:
      - (O)343, (O)450: Stone -> Pickaxe
      - (O)294, (O)295: Twig  -> Axe
      - Weeds / Fiber         -> Scythe (0 stamina)
    """
    nl = (name or "").lower()
    ol = (object_id or "").lower()
    if "twig" in nl or "branch" in nl or ol in ("(o)294", "(o)295"):
        return "axe", 30, 22.0
    if "stone" in nl or ol in ("(o)343", "(o)450"):
        return "pickaxe", 30, 22.0
    if "weed" in nl or "fiber" in nl:
        return "scythe", 24, 0.0
    return None, 0, 0.0


def clear_blocking_debris_ahead(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    episode: str,
    day: int,
    state: GameState,
    direction: int,
    *,
    scope: ObservationScope = ObservationScope.FARMING,
) -> tuple[GameState, bool]:
    """Legally clear one Stone/Twig/Weeds directly ahead on Farm using Pickaxe/Axe/Scythe."""
    if state.player.location != "Farm" or not state.map:
        return state, False
    ddx, ddy, _ = _DIRS[direction]
    tx, ty = state.player.tile_x + ddx, state.player.tile_y + ddy
    obj = next((o for o in state.map.interactables if o.tile_x == tx and o.tile_y == ty), None)
    if obj is None:
        return state, False
    tool_kw, swing_ticks, min_stam = _tool_for_debris(obj.name, obj.object_id)
    if tool_kw is None or state.player.stamina < min_stam:
        return state, False
    slot = next(
        (i.slot for i in state.player.inventory if tool_kw in i.name.lower() or tool_kw in i.item_id.lower()),
        None,
    )
    if slot is None:
        return state, False
    if state.player.current_tool_index != slot:
        state, _, _ = _submit_and_step(
            client, AgentAction(action_type="select_slot", params={"slot": slot}),
            journal, run_id=run_id, episode=episode, day=day, scope=scope,
        )
    state, _, _ = _submit_and_step(
        client, AgentAction(action_type="face", params={"direction": direction}),
        journal, run_id=run_id, episode=episode, day=day, scope=scope,
    )
    state, res, _ = _submit_and_step(
        client, AgentAction(action_type="use_tool", repeat_ticks=swing_ticks),
        journal, run_id=run_id, episode=episode, day=day, scope=scope,
    )
    if not res.ok:
        return state, False
    for _ in range(15):
        if not state.player.using_tool and state.player.can_move:
            break
        state, _, _ = _submit_and_step(
            client, AgentAction(action_type="noop", repeat_ticks=2),
            journal, run_id=run_id, episode=episode, day=day, scope=scope,
        )
    # Wait briefly for SDV to despawn broken debris from loc.Objects before checking.
    state, _, _ = _submit_and_step(
        client, AgentAction(action_type="noop", repeat_ticks=4),
        journal, run_id=run_id, episode=episode, day=day, scope=scope,
    )
    still_there = bool(
        state.map and any(o.tile_x == tx and o.tile_y == ty for o in state.map.interactables)
    )
    if not still_there:
        nav.blocked_edges = {e for e in nav.blocked_edges if not (e[0] == "Farm" and e[2] == (tx, ty))}
        nav.tile_penalties.pop(("Farm", (tx, ty)), None)
        nav.invalidate_full_map("Farm")
        nav.ensure_full_map(client, state)
        return state, True
    return state, False


def clear_front_yard_band(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    day: int,
    *,
    max_clears: int = 8,
    scope: ObservationScope = ObservationScope.FARMING,
) -> int:
    """Proactively clear Stone/Twig/Weeds in the front-yard row & stance lane before Day 1 planting."""
    st = client.get_state_strict(scope)
    if st.player.location != "Farm" or not st.farm or not st.farm.farmhouse_entry or not st.map:
        return 0
    hx, hy = st.farm.farmhouse_entry
    cleared = 0
    # Focus on a compact front-yard box: x in [hx-2, hx+4], y in [hy+3, hy+5] (rows 18..20).
    targets = sorted(
        (
            o for o in st.map.interactables
            if hx - 2 <= o.tile_x <= hx + 4 and hy + 3 <= o.tile_y <= hy + 5
            and _tool_for_debris(o.name, o.object_id)[0] is not None
        ),
        key=lambda o: (o.tile_y, abs(o.tile_x - hx)),
    )
    ep = f"yard_clear_d{day}"
    for obj in targets[:max_clears]:
        st = client.get_state_strict(scope)
        if st.player.stamina < 30.0:
            break
        # Approach from north (y-1) first (open y=17 highway!), then west/east/south.
        for d_from, (ax, ay) in ((2, (obj.tile_x, obj.tile_y - 1)), (1, (obj.tile_x - 1, obj.tile_y)), (3, (obj.tile_x + 1, obj.tile_y)), (0, (obj.tile_x, obj.tile_y + 1))):
            in_b, ok_p = nav.is_passable(st, ax, ay)
            if not (in_b and ok_p):
                continue
            st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (ax, ay), tol_px=6.0, max_steps=40)
            if ok_w:
                st, did = clear_blocking_debris_ahead(client, journal, nav, run_id, ep, day, st, d_from, scope=scope)
                if did:
                    cleared += 1
                break
    return cleared


def _bfs_reachable(state: GameState) -> set[tuple[int, int]]:
    m = state.map
    if not m:
        return set()
    start = (state.player.tile_x, state.player.tile_y)
    seen: set[tuple[int, int]] = {start}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy, _ in _DIRS:
            nx, ny = x + dx, y + dy
            if (nx, ny) in seen:
                continue
            u, v = nx - m.origin_x, ny - m.origin_y
            if 0 <= u < m.width and 0 <= v < m.height and m.passable_grid[v][u]:
                seen.add((nx, ny))
                q.append((nx, ny))
    return seen


def discover_clear_plots(state: GameState, count: int = 3) -> list[tuple[int, int]]:
    """Discover BFS-reachable, diggable, unobstructed farm tiles near player/farmhouse."""
    m = state.map
    f = state.farm
    if not m or not f or state.player.location != "Farm":
        return []
    occupied = {(o.tile_x, o.tile_y) for o in m.interactables}
    occupied |= {(c.tile_x, c.tile_y) for c in f.crops}
    reachable = _bfs_reachable(state)
    hx, hy = f.farmhouse_entry if f.farmhouse_entry else (64, 15)
    bx, by = f.shipping_bin_location if f.shipping_bin_location else (71, 14)

    def _is_candidate(x: int, y: int) -> bool:
        if (x, y) in occupied:
            return False
        # Keep clear of farmhouse porch, immediate front stairs, and shipping bin.
        if y <= hy + 2 and abs(x - hx) <= 1:
            return False
        if y <= hy + 1:
            return False
        if abs(x - bx) <= 2 and abs(y - by) <= 2:
            return False
        u, v = x - m.origin_x, y - m.origin_y
        if not (0 <= u < m.width and 0 <= v < m.height):
            return False
        if not m.passable_grid[v][u]:
            return False
        already_tilled = (x, y) in f.tilled_tiles
        if not already_tilled and m.diggable_grid and (v < len(m.diggable_grid) and u < len(m.diggable_grid[v])):
            if not m.diggable_grid[v][u]:
                return False
        # South approach stance (x, y+1) must be walkable, unobstructed, and BFS-reachable.
        us, vs = x - m.origin_x, (y + 1) - m.origin_y
        if not (0 <= us < m.width and 0 <= vs < m.height):
            return False
        if not m.passable_grid[vs][us] or (x, y + 1) in occupied:
            return False
        if (x, y + 1) not in reachable:
            return False
        return True

    # Prefer tiles close to the farmhouse stairs (hx, hy+2), favoring the open y<=hy+3 lane over y>=hy+5 debris.
    ax, ay = hx, hy + 2
    def _plot_score(x: int, y: int) -> int:
        open_n = 0
        for ddx, ddy, _ in _DIRS:
            u2, v2 = (x + ddx) - m.origin_x, (y + 1 + ddy) - m.origin_y
            if 0 <= u2 < m.width and 0 <= v2 < m.height and m.passable_grid[v2][u2]:
                open_n += 1
        row_pen = max(0, y - (hy + 3)) * 5
        pocket_pen = 6 if open_n < 3 else 0
        tilled_bonus = -10 if (x, y) in f.tilled_tiles else 0
        return abs(x - ax) + abs(y - ay) + row_pen + pocket_pen + tilled_bonus

    best_row: list[tuple[int, int]] = []
    best_dist = 10**9
    for y in range(m.origin_y, m.origin_y + m.height - 1):
        for x in range(m.origin_x, m.origin_x + m.width - count + 1):
            row = [(x + i, y) for i in range(count)]
            if all(_is_candidate(tx, ty) for tx, ty in row):
                dist = _plot_score(x, y)
                if dist < best_dist:
                    best_dist = dist
                    best_row = row
    if best_row:
        return best_row
    # Fallback: closest individual clear tiles to farmhouse stairs
    singles = []
    for y in range(m.origin_y, m.origin_y + m.height - 1):
        for x in range(m.origin_x, m.origin_x + m.width):
            if _is_candidate(x, y):
                singles.append((_plot_score(x, y), (x, y)))
    singles.sort(key=lambda item: item[0])
    return [t for _, t in singles[:count]]


def walk_to_tile(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    episode: str,
    day: int,
    target_tile: tuple[int, int],
    *,
    tol_px: float = 6.0,
    max_steps: int = 90,
) -> tuple[GameState, bool]:
    """Walk to target_tile using BFS + dynamic blocked-edge learning. Returns (state, reached)."""
    scope = ObservationScope.FARMING
    tx, ty = target_tile
    goal_px = 64.0 * tx
    goal_py = 64.0 * ty + 16.0
    state = client.get_state_strict(scope)
    nav.ensure_full_map(client, state)
    expected_loc = state.player.location
    stalls = 0
    replans = 0
    last_px = (state.player.x, state.player.y)
    recent_tiles: list[tuple[int, int]] = []

    for _ in range(max_steps):
        if state.player.location != expected_loc or state.menu.active_menu is not None:
            return state, False
        dx = goal_px - state.player.x
        dy = goal_py - state.player.y
        if abs(dx) <= tol_px and abs(dy) <= tol_px:
            return state, True

        pos = (state.player.tile_x, state.player.tile_y)
        recent_tiles.append(pos)
        if len(recent_tiles) > 10:
            recent_tiles.pop(0)
        # Hard oscillation circuit-breaker: repeated bouncing inside <=2 tiles stops looping immediately.
        if len(recent_tiles) >= 10 and len(set(recent_tiles)) <= 2:
            return state, False
        if pos != target_tile:
            step = bfs_next_dir_mem(state, {target_tile}, nav, allow_goal_blocked=True)
            if step is not None:
                d, n = step
                dist_px = abs(dx) + abs(dy)
                ticks = min(12, max(2, int(round(min(64.0 * n, dist_px) / 5.28)))) if dist_px > 96 else min(6, max(1, int(round(dist_px / 5.28))))
            else:
                if abs(dx) >= abs(dy):
                    d, ticks = (1 if dx > 0 else 3), min(6, max(1, int(round(abs(dx) / 5.28))))
                else:
                    d, ticks = (2 if dy > 0 else 0), min(6, max(1, int(round(abs(dy) / 5.28))))
                ddx, ddy, _ = _DIRS[d]
                if nav.is_edge_blocked(expected_loc, pos, (pos[0] + ddx, pos[1] + ddy)):
                    return state, False
        else:
            if abs(dx) > tol_px:
                d, ticks = (1 if dx > 0 else 3), min(6, max(1, int(round(abs(dx) / 5.28))))
            else:
                d, ticks = (2 if dy > 0 else 0), min(6, max(1, int(round(abs(dy) / 5.28))))

        before_tile = (state.player.tile_x, state.player.tile_y)
        state, _, _ = _submit_and_step(
            client,
            AgentAction(action_type="move", params={"direction": d}, repeat_ticks=ticks),
            journal, run_id=run_id, episode=episode, day=day, scope=scope,
        )
        cur_px = (state.player.x, state.player.y)
        move_dx = cur_px[0] - last_px[0]
        move_dy = cur_px[1] - last_px[1]
        # Axis-projected progress catches SDV corner-slide loops where pressing UP slides X sideways while Y is frozen!
        axis_prog = (-move_dy if d == 0 else move_dy if d == 2 else move_dx if d == 1 else -move_dx)
        perp_slide = (abs(move_dx) if d in (0, 2) else abs(move_dy))
        if axis_prog < 0.5 and perp_slide >= 1.5:
            # Corner-slide is actively clearing the corner! Continue the SAME direction instead of letting BFS pull back!
            state, _, _ = _submit_and_step(
                client,
                AgentAction(action_type="move", params={"direction": d}, repeat_ticks=10),
                journal, run_id=run_id, episode=episode, day=day, scope=scope,
            )
            cur_px = (state.player.x, state.player.y)
            move_dx = cur_px[0] - last_px[0]
            move_dy = cur_px[1] - last_px[1]
            axis_prog = (-move_dy if d == 0 else move_dy if d == 2 else move_dx if d == 1 else -move_dx)
        if axis_prog < 0.5:
            stalls += 1
            if stalls >= 2:
                # On Farm, try clearing Stone/Twig/Weeds directly ahead before sidestepping!
                state, cleared = clear_blocking_debris_ahead(client, journal, nav, run_id, episode, day, state, d, scope=scope)
                if cleared:
                    stalls = 0
                    recent_tiles.clear()
                    last_px = (state.player.x, state.player.y)
                    continue
                # Record collided edge/penalty and sidestep toward a genuinely passable neighbor.
                ddx, ddy, _ = _DIRS[d]
                nav.mark_blocked_edge(expected_loc, before_tile, (before_tile[0] + ddx, before_tile[1] + ddy))
                nudge = nav.pick_clear_sidestep(state, d)
                if nudge is None:
                    return state, False
                state, _, _ = _submit_and_step(
                    client,
                    AgentAction(action_type="move", params={"direction": nudge}, repeat_ticks=10),
                    journal, run_id=run_id, episode=episode, day=day, scope=scope,
                )
                replans += 1
                stalls = 0
                if replans > 8:
                    return state, False
        else:
            stalls = 0
        last_px = cur_px
    return state, False


def enter_farmhouse_nav(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    day: int,
) -> tuple[GameState, bool]:
    scope = ObservationScope.FARMING
    ep = f"d15_d{day}_enter_house"
    st = client.get_state_strict(scope)
    if st.player.location == "FarmHouse":
        return st, True
    if not st.farm or not st.farm.farmhouse_entry:
        return st, False
    hx, hy = st.farm.farmhouse_entry
    # Walk to the open tile south of the porch stairs first (hy+2), then align & enter door.
    st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (hx, hy + 2), tol_px=6.0, max_steps=120)
    if not ok_w and (abs(st.player.tile_x - hx) > 1 or abs(st.player.tile_y - (hy + 2)) > 1):
        nav.blocked_edges = {e for e in nav.blocked_edges if e[0] != "Farm"}
        nav.blocked_tiles = {t for t in nav.blocked_tiles if t[0] != "Farm"}
        st, ok_w = walk_to_tile(client, journal, nav, run_id, ep, day, (hx, hy + 2), tol_px=8.0, max_steps=140)
    if abs(st.player.tile_x - hx) > 1 or abs(st.player.tile_y - hy) > 3:
        return st, False
    door_x = 64.0 * hx
    for _ in range(18):
        if st.player.location == "FarmHouse":
            break
        if abs(st.player.x - door_x) > 2.0:
            dx_dir = 1 if st.player.x < door_x else 3
            st, _, _ = _submit_and_step(
                client, AgentAction(action_type="move", params={"direction": dx_dir}, repeat_ticks=1),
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
    for _ in range(20):
        if st.player.location == "FarmHouse" and st.player.can_move and not st.metadata.get("fade_to_black"):
            return st, True
        st, _ = _advance_and_read(client, 3, scope=scope)
    return st, (st.player.location == "FarmHouse")


def exit_farmhouse_nav(
    client: Any,
    journal: RunJournal,
    nav: NavMemory,
    run_id: str,
    day: int,
) -> tuple[GameState, bool]:
    scope = ObservationScope.FARMING
    ep = f"d15_d{day}_exit_house"
    st = client.get_state_strict(scope)
    if st.player.location == "Farm":
        return st, True
    if not st.map:
        return st, False
    farm_warps = [w for w in st.map.warps if w.get("target_name") == "Farm"]
    if not farm_warps:
        return st, False
    wx, wy = int(farm_warps[0]["x"]), int(farm_warps[0]["y"])
    st, _ = walk_to_tile(client, journal, nav, run_id, ep, day, (wx, wy - 1), tol_px=6.0)
    for _ in range(15):
        if st.player.location == "Farm" or st.menu.active_menu is not None:
            break
        st, _, _ = _submit_and_step(
            client, AgentAction(action_type="move", params={"direction": 2}, repeat_ticks=6),
            journal, run_id=run_id, episode=ep, day=day, scope=scope,
        )
    for _ in range(25):
        if st.player.location == "Farm" and st.player.can_move and not st.metadata.get("fade_to_black") and st.metadata.get("save_stage") == "ready":
            break
        st, _ = _advance_and_read(client, 3, scope=scope)
    if st.player.location != "Farm":
        return st, False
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
    return st, True

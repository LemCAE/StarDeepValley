"""Observation-driven Farm/FarmHouse navigation with dynamic blocked-edge memory (D15)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from stardeep.protocol import AgentAction, GameState, ObservationScope
from stardeep.recording.day_ledger import RunJournal
from stardeep.skills.daily import _advance_and_read, _submit_and_step

_DIRS = ((0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3))  # dx, dy, SDV facing


@dataclass
class NavMemory:
    """Remembers edges that actually collided during this run (fixes D14c_1 porch/bin snags)."""

    blocked_edges: set[tuple[str, tuple[int, int], tuple[int, int]]] = field(default_factory=set)
    blocked_tiles: set[tuple[str, tuple[int, int]]] = field(default_factory=set)
    max_return_minutes: int = 120  # conservative initial estimate before first return

    def mark_blocked_edge(self, location: str, src: tuple[int, int], dst: tuple[int, int]) -> None:
        self.blocked_edges.add((location, src, dst))

    def is_edge_blocked(self, location: str, src: tuple[int, int], dst: tuple[int, int]) -> bool:
        return (location, src, dst) in self.blocked_edges or (location, dst) in self.blocked_tiles

    def update_return_time(self, elapsed_game_minutes: int) -> None:
        if elapsed_game_minutes > 0:
            self.max_return_minutes = max(self.max_return_minutes, elapsed_game_minutes)


def bfs_next_dir_mem(
    state: GameState,
    goals: set[tuple[int, int]],
    nav: NavMemory,
    *,
    allow_goal_blocked: bool = True,
) -> tuple[int, int] | None:
    """BFS using observed passable_grid minus empirically blocked edges."""
    m = state.map
    if not m or not goals:
        return None
    loc = state.player.location
    start = (state.player.tile_x, state.player.tile_y)
    if start in goals:
        return None
    q: deque[tuple[int, int]] = deque([start])
    prev: dict[tuple[int, int], tuple[tuple[int, int], int]] = {}
    seen: set[tuple[int, int]] = {start}
    reached: tuple[int, int] | None = None
    while q:
        x, y = q.popleft()
        if (x, y) in goals:
            reached = (x, y)
            break
        for dx, dy, d in _DIRS:
            nx, ny = x + dx, y + dy
            if (nx, ny) in seen:
                continue
            u, v = nx - m.origin_x, ny - m.origin_y
            if not (0 <= u < m.width and 0 <= v < m.height):
                continue
            is_goal = (nx, ny) in goals
            if nav.is_edge_blocked(loc, (x, y), (nx, ny)) and not is_goal:
                continue
            if not m.passable_grid[v][u] and not (allow_goal_blocked and is_goal):
                continue
            seen.add((nx, ny))
            prev[(nx, ny)] = ((x, y), d)
            q.append((nx, ny))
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
        if m.diggable_grid and (v < len(m.diggable_grid) and u < len(m.diggable_grid[v])):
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

    # Prefer tiles close to (hx - 2, hy + 5) or current player position.
    px, py = state.player.tile_x, state.player.tile_y
    best_row: list[tuple[int, int]] = []
    best_dist = 10**9
    for y in range(m.origin_y, m.origin_y + m.height - 1):
        for x in range(m.origin_x, m.origin_x + m.width - count + 1):
            row = [(x + i, y) for i in range(count)]
            if all(_is_candidate(tx, ty) for tx, ty in row):
                dist = abs(x - px) + abs(y - py)
                if dist < best_dist:
                    best_dist = dist
                    best_row = row
    if best_row:
        return best_row
    # Fallback: closest individual clear tiles
    singles = []
    for y in range(m.origin_y, m.origin_y + m.height - 1):
        for x in range(m.origin_x, m.origin_x + m.width):
            if _is_candidate(x, y):
                singles.append((abs(x - px) + abs(y - py), (x, y)))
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
    expected_loc = state.player.location
    stalls = 0
    replans = 0
    last_px = (state.player.x, state.player.y)

    for _ in range(max_steps):
        if state.player.location != expected_loc or state.menu.active_menu is not None:
            return state, False
        dx = goal_px - state.player.x
        dy = goal_py - state.player.y
        if abs(dx) <= tol_px and abs(dy) <= tol_px:
            return state, True

        pos = (state.player.tile_x, state.player.tile_y)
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
        if abs(cur_px[0] - last_px[0]) < 0.5 and abs(cur_px[1] - last_px[1]) < 0.5:
            stalls += 1
            if stalls >= 2:
                # Record blocked directional edge so BFS actually routes around it!
                ddx, ddy, _ = _DIRS[d]
                nav.mark_blocked_edge(expected_loc, before_tile, (before_tile[0] + ddx, before_tile[1] + ddy))
                nudge = (d + 1) % 4 if replans % 2 == 0 else (d + 3) % 4
                state, _, _ = _submit_and_step(
                    client,
                    AgentAction(action_type="move", params={"direction": nudge}, repeat_ticks=12),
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

"""D13 legal sleep, cancel control, indoor BFS, and day-transition verification."""

from __future__ import annotations

from collections import deque
import re
import time
from typing import Any, Callable

from stardeep.protocol import ActionLevel, AgentAction, GameState, ObservationScope
from stardeep.recording.day_ledger import RunJournal, inventory_multiset

_SAFE_SAVE_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_DIRS = ((0, -1, 0), (1, 0, 1), (0, 1, 2), (-1, 0, 3))  # dx, dy, SDV facing dir


def validate_save_folder_name(name: str) -> str:
    if not name or not _SAFE_SAVE_RE.match(name):
        raise ValueError(f"Unsafe save folder name: {name!r}")
    return name


def game_clock_minutes(hhmm: int) -> int:
    """Convert SDV HHMM clock (including 24xx/25xx) into linear minutes."""
    return 60 * (hhmm // 100) + (hhmm % 100)


def _bed_goal_tiles(state: GameState) -> set[tuple[int, int]]:
    m = state.map
    if not m:
        return set()
    goals: set[tuple[int, int]] = set()
    for tx, ty in m.bed_tiles:
        goals.add((tx, ty))
    if m.bed_spot is not None:
        goals.add(tuple(m.bed_spot))
    return goals


def _bed_adjacent_tiles(state: GameState) -> set[tuple[int, int]]:
    m = state.map
    if not m:
        return set()
    bed = _bed_goal_tiles(state)
    adj: set[tuple[int, int]] = set()
    for bx, by in bed:
        for dx, dy, _ in _DIRS:
            nx, ny = bx + dx, by + dy
            if (nx, ny) in bed:
                continue
            u, v = nx - m.origin_x, ny - m.origin_y
            if 0 <= u < m.width and 0 <= v < m.height and m.passable_grid[v][u]:
                adj.add((nx, ny))
    return adj


def bfs_next_dir(
    state: GameState,
    goals: set[tuple[int, int]],
    *,
    allow_goal_blocked: bool = True,
) -> tuple[int, int] | None:
    """Return (direction, run_length) for the shortest BFS step toward any goal tile."""
    m = state.map
    if not m or not goals:
        return None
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
            if not m.passable_grid[v][u] and not (allow_goal_blocked and is_goal):
                continue
            seen.add((nx, ny))
            prev[(nx, ny)] = ((x, y), d)
            q.append((nx, ny))
    if reached is None:
        return None
    path_dirs: list[int] = []
    cur = reached
    while cur != start:
        parent, d = prev[cur]
        path_dirs.append(d)
        cur = parent
    path_dirs.reverse()
    if not path_dirs:
        return None
    first = path_dirs[0]
    run = 1
    while run < len(path_dirs) and path_dirs[run] == first:
        run += 1
    return first, run


def verify_day_transition(
    before: GameState,
    after: GameState,
    *,
    events: list[dict[str, Any]],
    had_bed_trigger: bool,
    had_confirm: bool,
    had_morning_action: bool,
) -> tuple[bool, dict[str, Any]]:
    reasons: list[str] = []
    if not had_bed_trigger:
        reasons.append("missing_bed_trigger")
    if not had_confirm:
        reasons.append("missing_confirm")
    if not had_morning_action:
        reasons.append("missing_morning_action")
    if after.player.name != before.player.name:
        reasons.append("identity_changed")
    if after.player.passed_out:
        reasons.append("passed_out")
    day_delta = after.time.days_played - before.time.days_played
    if day_delta != 1:
        reasons.append("day_delta")
    if not after.metadata.get("world_ready", False):
        reasons.append("world_not_ready")
    if after.metadata.get("save_stage") not in ("ready", None):
        reasons.append("save_stage_not_ready")
    if after.menu.active_menu is not None:
        reasons.append("menu_still_open")
    ev_types = [e.get("event_type") for e in events]
    has_day_ending = "day_ending" in ev_types
    has_day_started = "day_started" in ev_types
    has_saving = "saving" in ev_types
    has_saved = "saved" in ev_types
    if not has_day_started:
        reasons.append("missing_day_started_event")
    if not has_day_ending:
        reasons.append("missing_day_ending_event")
    return len(reasons) == 0, {
        "reasons": reasons,
        "day_delta": day_delta,
        "before_date": f"Y{before.time.year}-{before.time.season}-D{before.time.day_of_month}",
        "after_date": f"Y{after.time.year}-{after.time.season}-D{after.time.day_of_month}",
        "before_clock": before.time.time_of_day,
        "after_clock": after.time.time_of_day,
        "before_money": before.player.money,
        "after_money": after.player.money,
        "before_weather": before.time.weather,
        "after_weather": after.time.weather,
        "tomorrow_weather_before": before.time.tomorrow_weather,
        "before_stamina": before.player.stamina,
        "after_stamina": after.player.stamina,
        "events_seen": ev_types,
        "has_saving": has_saving,
        "has_saved": has_saved,
    }


def _snapshot_summary(s: GameState) -> dict[str, Any]:
    return {
        "tick": s.tick,
        "location": s.player.location,
        "pos": [round(s.player.x, 1), round(s.player.y, 1)],
        "tile": [s.player.tile_x, s.player.tile_y],
        "facing": s.player.facing,
        "can_move": s.player.can_move,
        "is_in_bed": s.player.is_in_bed,
        "passed_out": s.player.passed_out,
        "money": s.player.money,
        "stamina": round(s.player.stamina, 1),
        "day": s.time.day_of_month,
        "days_played": s.time.days_played,
        "season": s.time.season,
        "year": s.time.year,
        "time_of_day": s.time.time_of_day,
        "weather": s.time.weather,
        "tomorrow_weather": s.time.tomorrow_weather,
        "active_menu": s.menu.active_menu,
        "is_question": s.menu.is_question,
        "choice_keys": list(s.menu.choice_keys),
        "selected_response": s.menu.selected_response,
        "save_stage": s.metadata.get("save_stage"),
        "is_saving": s.metadata.get("is_saving"),
        "new_day": s.metadata.get("new_day"),
        "new_day_sync_active": s.metadata.get("new_day_sync_active"),
        "fade_to_black": s.metadata.get("fade_to_black"),
        "world_ready": s.metadata.get("world_ready"),
    }


def _is_sleep_question(state: GameState) -> bool:
    if not state.menu.is_dialogue or not state.menu.is_question:
        return False
    keys = {k.lower() for k in state.menu.choice_keys}
    return "yes" in keys and "no" in keys


def _advance_and_read(
    client: Any,
    ticks: int,
    *,
    scope: ObservationScope = ObservationScope.FARMING,
    timeout_s: float = 20.0,
) -> tuple[GameState, dict[str, Any]]:
    """Advance ticks safely in Step mode, recording exact drift without swallowing it."""
    before = client.get_state(scope)
    if before.paused:
        client.step_ticks(ticks)
    expected = before.tick + ticks
    deadline = time.monotonic() + timeout_s
    after = client.get_state(scope)
    while after.tick < expected and after.metadata.get("world_ready", False):
        if time.monotonic() > deadline:
            break
        if after.metadata.get("save_stage") in ("saving", "day_sync", "new_day"):
            time.sleep(0.05)
        after = client.get_state(scope)
    info = {
        "before_tick": before.tick,
        "requested_ticks": ticks,
        "expected_tick": expected,
        "observed_tick": after.tick,
        "drift": after.tick - expected,
        "save_stage": after.metadata.get("save_stage"),
        "world_ready": after.metadata.get("world_ready"),
        "pending_steps": after.metadata.get("pending_steps"),
    }
    return after, info


def _submit_and_step(
    client: Any,
    action: AgentAction,
    journal: RunJournal,
    *,
    run_id: str,
    episode: str,
    day: int,
    scope: ObservationScope = ObservationScope.FARMING,
) -> tuple[GameState, Any, dict[str, Any]]:
    cur_before = client.event_cursor()
    before = client.get_state_strict(scope)
    t0 = time.perf_counter()
    res = client.submit_action(action)
    if res.ok and before.paused:
        after, step_info = _advance_and_read(client, max(1, action.repeat_ticks), scope=scope)
    else:
        after = client.get_state_strict(scope)
        step_info = {"before_tick": before.tick, "requested_ticks": 0, "expected_tick": before.tick, "observed_tick": after.tick, "drift": 0}
    evs = [e.model_dump(mode="json") for e in client.get_events_since(cur_before)]
    journal.append_action({
        "run_id": run_id,
        "episode": episode,
        "day": day,
        "action_id": action.action_id,
        "action_type": action.action_type,
        "params": action.params,
        "repeat_ticks": action.repeat_ticks,
        "ok": res.ok,
        "error_code": res.error_code,
        "message": res.message,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "before": _snapshot_summary(before),
        "after": _snapshot_summary(after),
        "step_info": step_info,
        "events": evs,
    })
    return after, res, step_info


def _bed_approach_step(
    state: GameState,
    bed_tiles: set[tuple[int, int]],
    *,
    entering: bool,
) -> tuple[int, int] | None:
    """Walk toward bed center (entering=True) or fully outside bed_tiles (entering=False)."""
    m = state.map
    if not m or not bed_tiles:
        return None
    if not entering:
        adj = _bed_adjacent_tiles(state)
        if not adj:
            return None
        step = bfs_next_dir(state, adj, allow_goal_blocked=False)
        if step is not None:
            return step
        # Fallback: move away from nearest bed tile center
        bx, by = m.bed_spot if m.bed_spot is not None else next(iter(bed_tiles))
        dx = state.player.x - 64 * bx
        dy = state.player.y - 64 * by
        if abs(dx) >= abs(dy):
            return (1 if dx >= 0 else 3), 1
        return (2 if dy >= 0 else 0), 1

    # Entering: align to the bed_spot row (e.g. y=9) BEFORE reaching the bed column
    # so the farmer walks straight into bed instead of rubbing along the footboard.
    bx, by = m.bed_spot if m.bed_spot is not None else next(iter(bed_tiles))
    target_px = 64.0 * bx
    target_py = 64.0 * by
    pos = (state.player.tile_x, state.player.tile_y)
    if pos in bed_tiles:
        dx = target_px - state.player.x
        dy = target_py - state.player.y
        if abs(dx) > 4:
            ticks = min(6, max(1, int(abs(dx) / 5.28))) if abs(dx) > 16 else 1
            return (1 if dx > 0 else 3), ticks
        if abs(dy) > 4:
            ticks = min(6, max(1, int(abs(dy) / 5.28))) if abs(dy) > 16 else 1
            return (2 if dy > 0 else 0), ticks
        return None
    # When directly to the side of the bed along an unobstructed row segment,
    # step onto row `by` first so we walk straight in rather than rubbing the footboard.
    min_bx = min(t[0] for t in bed_tiles)
    max_bx = max(t[0] for t in bed_tiles)
    if pos[1] != by and (pos[0] < min_bx or pos[0] > max_bx):
        lo_x = pos[0] if pos[0] < min_bx else max_bx + 1
        hi_x = (min_bx - 1) if pos[0] < min_bx else pos[0]
        row_clear = all(
            0 <= x - m.origin_x < m.width
            and 0 <= by - m.origin_y < m.height
            and bool(m.passable_grid[by - m.origin_y][x - m.origin_x])
            for x in range(lo_x, hi_x + 1)
        )
        if row_clear:
            row_step = bfs_next_dir(state, {(pos[0], by)}, allow_goal_blocked=False)
            if row_step is not None:
                return row_step
    return bfs_next_dir(state, {(bx, by)} | bed_tiles, allow_goal_blocked=True)


class SleepCancelSkill:
    """Negative control: approach bed, trigger sleep prompt, cancel via 'No', verify no-op."""

    def __init__(self, journal: RunJournal, run_id: str) -> None:
        self.journal = journal
        self.run_id = run_id

    def run(self, client: Any, *, episode: str = "cancel_control") -> dict[str, Any]:
        scope = ObservationScope.FARMING
        start_state = client.get_state_strict(scope)
        start_inv = inventory_multiset([i.model_dump() for i in start_state.player.inventory])
        day = start_state.time.days_played
        bed_triggered = False
        cancelled = False
        mode = "prompt_cancel"
        stall = 0
        replans = 0
        step_cap = 160
        last_px = (start_state.player.x, start_state.player.y)
        bed_tiles = _bed_goal_tiles(start_state)
        state = start_state
        # If starting in/on bed, first exit cleanly before re-entering to trigger sleep prompt.
        phase = "exit_bed" if (state.player.is_in_bed or (state.player.tile_x, state.player.tile_y) in bed_tiles) else "enter_bed"
        exit_clear_ticks = 0

        for _ in range(step_cap):
            if _is_sleep_question(state):
                bed_triggered = True
                if state.menu.transitioning or state.menu.safety_timer > 0 or state.menu.question_finish_pause_timer > 0:
                    state, _, _ = _submit_and_step(client, AgentAction(action_type="noop", repeat_ticks=1), self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope)
                    continue
                state, conf_res, _ = _submit_and_step(
                    client,
                    AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"choice_key": "No", "expected_menu": "DialogueBox", "expected_choice_key": "No"}),
                    self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                )
                if not conf_res.ok:
                    return {"ok": False, "mode": mode, "reason": f"confirm_no_failed:{conf_res.error_code}"}
                cancelled = True
                break
            if state.menu.active_menu is not None:
                return {"ok": False, "mode": mode, "reason": f"unexpected_menu:{state.menu.active_menu}"}

            pos = (state.player.tile_x, state.player.tile_y)
            if phase == "exit_bed":
                if not state.player.is_in_bed and pos not in bed_tiles:
                    exit_clear_ticks += 1
                    if exit_clear_ticks >= 2:
                        phase = "enter_bed"
                        continue
                else:
                    exit_clear_ticks = 0
                step = _bed_approach_step(state, bed_tiles, entering=False)
                if step is None:
                    return {"ok": False, "mode": mode, "reason": "no_exit_from_bed"}
                d, _ = step
                state, _, _ = _submit_and_step(
                    client, AgentAction(action_type="move", params={"direction": d}, repeat_ticks=4),
                    self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                )
                last_px = (state.player.x, state.player.y)
                continue

            step = _bed_approach_step(state, bed_tiles, entering=True)
            if step is None:
                # Centered on bed without prompt: try interact once, then exit and retry.
                state, _, _ = _submit_and_step(
                    client, AgentAction(action_type="interact"),
                    self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                )
                if _is_sleep_question(state):
                    continue
                replans += 1
                if replans > 2:
                    break
                phase = "exit_bed"
                exit_clear_ticks = 0
                continue
            d, n = step
            dist = min(abs(state.player.tile_x - bx) + abs(state.player.tile_y - by) for bx, by in bed_tiles)
            ticks = min(4, max(1, int(round(64.0 / 5.28 / 3)))) if dist <= 1 else min(12, max(2, 6 * n))
            state, _, _ = _submit_and_step(
                client, AgentAction(action_type="move", params={"direction": d}, repeat_ticks=ticks),
                self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
            )
            cur_px = (state.player.x, state.player.y)
            if abs(cur_px[0] - last_px[0]) < 0.5 and abs(cur_px[1] - last_px[1]) < 0.5:
                stall += 1
                if stall >= 3:
                    state, _, _ = _submit_and_step(
                        client, AgentAction(action_type="interact"),
                        self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                    )
                    replans += 1
                    stall = 0
                    if replans > 4:
                        break
            else:
                stall = 0
            last_px = cur_px

        if not cancelled:
            return {"ok": False, "mode": mode, "bed_triggered": bed_triggered, "cancelled": False, "reason": "did_not_trigger_and_cancel"}

        # Observe >= 60 controllable ticks after cancel.
        obs_ticks = 0
        for _ in range(6):
            state, _, _ = _submit_and_step(
                client, AgentAction(action_type="noop", repeat_ticks=12),
                self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
            )
            obs_ticks += 12
        # Verify player can still move after cancel.
        pos_before_mv = (state.player.x, state.player.y)
        move_ok = False
        for d in (3, 2, 1, 0):
            state, res, _ = _submit_and_step(
                client, AgentAction(action_type="move", params={"direction": d}, repeat_ticks=4),
                self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
            )
            if res.ok and (abs(state.player.x - pos_before_mv[0]) > 0.5 or abs(state.player.y - pos_before_mv[1]) > 0.5):
                move_ok = True
                break
        end_inv = inventory_multiset([i.model_dump() for i in state.player.inventory])
        unchanged = (
            state.time.days_played == start_state.time.days_played
            and state.time.day_of_month == start_state.time.day_of_month
            and state.player.money == start_state.player.money
            and end_inv == start_inv
            and state.menu.active_menu is None
        )
        ok = bed_triggered and cancelled and unchanged and move_ok and obs_ticks >= 60
        return {
            "ok": ok,
            "mode": mode,
            "bed_triggered": bed_triggered,
            "cancelled": cancelled,
            "unchanged": unchanged,
            "move_restored": move_ok,
            "observed_ticks_after": obs_ticks,
            "before_date": f"Y{start_state.time.year}-{start_state.time.season}-D{start_state.time.day_of_month}",
            "after_date": f"Y{state.time.year}-{state.time.season}-D{state.time.day_of_month}",
            "money_delta": state.player.money - start_state.player.money,
        }


class SleepNightSkill:
    """Legitimate full sleep cycle: locate bed -> trigger -> confirm once -> settle -> morning check."""

    def __init__(
        self,
        journal: RunJournal,
        run_id: str,
        *,
        wait_batch_ticks: int = 5,
        max_ticks: int = 12000,
        max_wall_s: float = 120.0,
    ) -> None:
        self.journal = journal
        self.run_id = run_id
        self.wait_batch_ticks = wait_batch_ticks
        self.max_ticks = max_ticks
        self.max_wall_s = max_wall_s

    def run(self, client: Any, *, episode: str = "night_1") -> dict[str, Any]:
        scope = ObservationScope.FARMING
        t_start = time.monotonic()
        cursor_start = client.event_cursor()
        before = client.get_state_strict(scope)
        day = before.time.days_played
        bed_tiles = _bed_goal_tiles(before)
        if not bed_tiles:
            return {"ok": False, "reason": "no_bed_tiles_observed", "episode": episode}

        state = before
        had_bed_trigger = False
        had_confirm = False
        transition_samples: list[dict[str, Any]] = []
        menus_handled: list[dict[str, Any]] = []
        tick_drifts = 0
        stall = 0
        replans = 0
        last_px = (state.player.x, state.player.y)
        phase = "exit_bed" if (state.player.is_in_bed or (state.player.tile_x, state.player.tile_y) in bed_tiles) else "enter_bed"
        exit_clear_ticks = 0

        # Phase 1: Exit bed if already in bed, then walk into bed center to trigger sleep prompt.
        for _ in range(180):
            if time.monotonic() - t_start > self.max_wall_s:
                return {"ok": False, "reason": "wall_timeout_approach", "episode": episode}
            if _is_sleep_question(state):
                had_bed_trigger = True
                break
            if state.menu.active_menu is not None:
                return {"ok": False, "reason": f"unexpected_menu_approach:{state.menu.active_menu}", "episode": episode}
            pos = (state.player.tile_x, state.player.tile_y)
            if phase == "exit_bed":
                if not state.player.is_in_bed and pos not in bed_tiles:
                    exit_clear_ticks += 1
                    if exit_clear_ticks >= 2:
                        phase = "enter_bed"
                        continue
                else:
                    exit_clear_ticks = 0
                step = _bed_approach_step(state, bed_tiles, entering=False)
                if step is None:
                    return {"ok": False, "reason": "no_exit_from_bed", "episode": episode}
                d, _ = step
                state, _, _ = _submit_and_step(
                    client, AgentAction(action_type="move", params={"direction": d}, repeat_ticks=4),
                    self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                )
                last_px = (state.player.x, state.player.y)
                continue

            step = _bed_approach_step(state, bed_tiles, entering=True)
            if step is None:
                state, _, _ = _submit_and_step(
                    client, AgentAction(action_type="interact"),
                    self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                )
                if _is_sleep_question(state):
                    continue
                replans += 1
                if replans > 2:
                    return {"ok": False, "reason": "bed_prompt_never_triggered", "episode": episode}
                phase = "exit_bed"
                exit_clear_ticks = 0
                continue
            d, n = step
            dist = min(abs(state.player.tile_x - bx) + abs(state.player.tile_y - by) for bx, by in bed_tiles)
            ticks = min(4, max(1, int(round(64.0 / 5.28 / 3)))) if dist <= 1 else min(12, max(2, 6 * n))
            state, _, _ = _submit_and_step(
                client, AgentAction(action_type="move", params={"direction": d}, repeat_ticks=ticks),
                self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
            )
            cur_px = (state.player.x, state.player.y)
            if abs(cur_px[0] - last_px[0]) < 0.5 and abs(cur_px[1] - last_px[1]) < 0.5:
                stall += 1
                if stall >= 2:
                    # Subpixel corner snag near bed frame: nudge orthogonally toward bed_spot center.
                    bx, by = state.map.bed_spot if (state.map and state.map.bed_spot) else next(iter(bed_tiles))
                    if d in (1, 3):
                        nudge_d = 0 if state.player.y > 64.0 * by else 2
                    else:
                        nudge_d = 3 if state.player.x > 64.0 * bx else 1
                    state, _, _ = _submit_and_step(
                        client, AgentAction(action_type="move", params={"direction": nudge_d}, repeat_ticks=4),
                        self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                    )
                    replans += 1
                    stall = 0
                    if replans > 6:
                        state, _, _ = _submit_and_step(
                            client, AgentAction(action_type="interact"),
                            self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                        )
                        if not _is_sleep_question(state):
                            return {"ok": False, "reason": "stalled_approaching_bed", "episode": episode}
            else:
                stall = 0
            last_px = cur_px

        if not had_bed_trigger:
            return {"ok": False, "reason": "bed_prompt_never_triggered", "episode": episode}

        # Phase 2: Wait for dialogue ready, select Yes, confirm EXACTLY ONCE.
        for _ in range(60):
            if not state.menu.transitioning and state.menu.safety_timer <= 0 and state.menu.question_finish_pause_timer <= 0:
                break
            state, _, _ = _submit_and_step(
                client, AgentAction(action_type="noop", repeat_ticks=1),
                self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
            )
        state, conf_res, _ = _submit_and_step(
            client,
            AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"choice_key": "Yes", "expected_menu": "DialogueBox", "expected_choice_key": "Yes"}),
            self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
        )
        if not conf_res.ok:
            return {"ok": False, "reason": f"confirm_yes_failed:{conf_res.error_code}", "episode": episode}
        had_confirm = True

        # Phase 3: Night transition wait & menu handling (do NOT force-close or kill during save!).
        wait_ticks = 0
        morning_stable_count = 0
        shipping_confirmed = False
        while wait_ticks < self.max_ticks and (time.monotonic() - t_start) < self.max_wall_s:
            state, step_info = _advance_and_read(client, self.wait_batch_ticks, scope=scope, timeout_s=20.0)
            wait_ticks += max(1, step_info["observed_tick"] - step_info["before_tick"])
            if step_info["drift"] != 0:
                tick_drifts += 1
            if len(transition_samples) < 40 or step_info["drift"] != 0 or state.menu.active_menu is not None:
                transition_samples.append({
                    "wait_ticks": wait_ticks,
                    "wall_s": round(time.monotonic() - t_start, 2),
                    "state": _snapshot_summary(state),
                    "step_info": step_info,
                })

            if state.menu.is_shipping_screen:
                if not shipping_confirmed and state.menu.shipping_intro_done and not state.menu.shipping_outro:
                    menus_handled.append({
                        "menu": "ShippingMenu",
                        "totals": list(state.menu.shipping_totals),
                        "items": list(state.menu.shipping_items),
                        "tick": state.tick,
                    })
                    state, _, _ = _submit_and_step(
                        client,
                        AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"expected_menu": "ShippingMenu"}),
                        self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                    )
                    shipping_confirmed = True
                continue

            if state.menu.is_level_up:
                if state.menu.level_up_profession_chooser:
                    return {
                        "ok": False,
                        "reason": "profession_choice_pause",
                        "episode": episode,
                        "menus_handled": menus_handled,
                        "transition_samples": transition_samples,
                    }
                if state.menu.level_up_is_active and state.menu.level_up_timer <= 0:
                    menus_handled.append({"menu": "LevelUpMenu", "tick": state.tick})
                    state, _, _ = _submit_and_step(
                        client,
                        AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="menu_confirm", params={"expected_menu": "LevelUpMenu"}),
                        self.journal, run_id=self.run_id, episode=episode, day=day, scope=scope,
                    )
                continue

            if state.menu.is_save_menu or state.metadata.get("is_saving"):
                # Never interrupt save! Just keep stepping.
                continue

            if state.menu.active_menu is not None:
                return {
                    "ok": False,
                    "reason": f"unknown_menu_paused:{state.menu.active_menu}",
                    "episode": episode,
                    "menus_handled": menus_handled,
                    "state": _snapshot_summary(state),
                    "transition_samples": transition_samples,
                }

            # Check morning stabilization.
            if (
                state.metadata.get("world_ready", False)
                and state.metadata.get("save_stage") == "ready"
                and state.time.days_played > before.time.days_played
                and state.player.can_move
                and not state.metadata.get("fade_to_black", False)
            ):
                morning_stable_count += 1
                if morning_stable_count >= 2:
                    break
            else:
                morning_stable_count = 0

        # Protect active save if we timed out while saving.
        while state.metadata.get("is_saving") and (time.monotonic() - t_start) < self.max_wall_s + 45.0:
            state, _ = _advance_and_read(client, 5, scope=scope, timeout_s=20.0)

        # Phase 4: One real morning action verification (face change).
        orig_facing = state.player.facing
        target_facing = (orig_facing + 1) % 4
        after_act, act_res, _ = _submit_and_step(
            client,
            AgentAction(level=ActionLevel.A0_RAW, action_type="face", params={"direction": target_facing}),
            self.journal, run_id=self.run_id, episode=episode, day=state.time.days_played, scope=scope,
        )
        had_morning_action = bool(act_res.ok and after_act.player.facing == target_facing)
        # Re-read second stable morning frame.
        after_final = client.get_state_strict(scope)
        evs = [e.model_dump(mode="json") for e in client.get_events_since(cursor_start)]
        ok, verify_info = verify_day_transition(
            before,
            after_final,
            events=evs,
            had_bed_trigger=had_bed_trigger,
            had_confirm=had_confirm,
            had_morning_action=had_morning_action,
        )
        result = {
            "ok": ok,
            "episode": episode,
            "wall_s": round(time.monotonic() - t_start, 2),
            "wait_ticks": wait_ticks,
            "total_tick_delta": after_final.tick - before.tick,
            "tick_drifts": tick_drifts,
            "menus_handled": menus_handled,
            "verify": verify_info,
            "before": _snapshot_summary(before),
            "after": _snapshot_summary(after_final),
            "transition_samples_count": len(transition_samples),
            "transition_samples": transition_samples[:20],
        }
        self.journal.append_day(result)
        return result

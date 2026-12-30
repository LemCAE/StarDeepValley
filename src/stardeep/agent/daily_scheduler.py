"""D16 unified daily schedule generator (fixed morning plan vs rolling replan)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from stardeep.protocol import GameState
from stardeep.skills.daily import game_clock_minutes

PARSNIP_SEED = "(O)472"
PARSNIP_HARVEST = "(O)24"
STAMINA_RESERVE = 20.0
LATEST_RETURN_CLOCK = 2200


@dataclass(frozen=True)
class WeekGoals:
    day1_plots: int = 3
    harvest_done: bool = False
    bought_and_planted: bool = False
    fish_caught: bool = False
    payout_received: bool = False

    def all_done(self) -> bool:
        return self.harvest_done and self.bought_and_planted and self.fish_caught and self.payout_received


@dataclass(frozen=True)
class ScheduledTask:
    task_id: str
    kind: str  # harvest | ship | water | buy_and_plant | fish | plant | return_sleep
    latest_depart: int  # HHMM
    est_roundtrip_min: int
    params: dict[str, Any] = field(default_factory=dict)


def _has_rod(state: GameState) -> bool:
    return any(
        i.is_tool and ("rod" in i.name.lower() or "pole" in i.name.lower() or "fishingrod" in i.item_id.lower())
        for i in state.player.inventory
    )


def _count_item(state: GameState, item_id: str) -> int:
    return sum(i.quantity for i in state.player.inventory if i.item_id == item_id)


def _count_fish(state: GameState) -> int:
    return sum(
        i.quantity
        for i in state.player.inventory
        if (not i.is_tool) and (i.category in ("-4", "Fish") or "fish" in i.category.lower())
    )


def generate_day_plan(state: GameState, goals: WeekGoals, *, shop_open_today: bool = True) -> list[ScheduledTask]:
    """Deterministic unified schedule generator used by BOTH fixed and rolling branches.

    Priority:
      1. Due harvests, shipping, and unwatered crops (on dry days)
      2. Unmet week goals: buy_and_plant (if shop open & affordable), fish (Day >= 2), plant remaining seeds
      3. Sort within tier by latest_depart ascending, then est_roundtrip_min ascending, then task_id.
    """
    tier1: list[ScheduledTask] = []
    tier2: list[ScheduledTask] = []
    crops = state.farm.crops if state.farm else []
    ready = [c for c in crops if c.ready_to_harvest and not c.dead]
    unwatered = [c for c in crops if not c.watered and not c.dead and not c.ready_to_harvest]
    parsnips = _count_item(state, PARSNIP_HARVEST)
    fish_in_bag = _count_fish(state)
    seeds = _count_item(state, PARSNIP_SEED)
    is_rain = bool(state.time.is_raining)
    day = state.time.days_played

    if ready:
        tier1.append(ScheduledTask("t_harvest", "harvest", 1930, 30, {"count": len(ready)}))
    if parsnips > 0 or fish_in_bag > 0 or ready:
        tier1.append(ScheduledTask("t_ship", "ship", 2030, 20))
    if unwatered and not is_rain:
        tier1.append(ScheduledTask("t_water", "water", 1900, 30, {"count": len(unwatered)}))

    if not goals.bought_and_planted and shop_open_today and state.player.money >= 40 and state.time.time_of_day < 1600:
        tier2.append(ScheduledTask("t_buy_plant", "buy_and_plant", 1530, 120, {"qty": 2}))
    if not goals.fish_caught and day >= 2 and state.time.time_of_day < 1900:
        tier2.append(ScheduledTask("t_fish", "fish", 1730, 180, {"has_rod": _has_rod(state)}))
    if seeds > 0 and len(crops) < 4 and state.player.stamina >= STAMINA_RESERVE + 10:
        tier2.append(ScheduledTask("t_plant", "plant", 1830, 40, {"target_count": min(4, len(crops) + seeds)}))

    key = lambda t: (t.latest_depart, t.est_roundtrip_min, t.task_id)
    plan = sorted(tier1, key=key) + sorted(tier2, key=key)
    plan.append(ScheduledTask("t_sleep", "return_sleep", LATEST_RETURN_CLOCK, 30))
    return plan


def can_attempt_task(task: ScheduledTask, state: GameState) -> bool:
    """Shared safety gate: check clock margin and stamina reserve."""
    if task.kind == "return_sleep":
        return True
    cur_m = game_clock_minutes(state.time.time_of_day)
    latest_m = game_clock_minutes(task.latest_depart)
    if cur_m > latest_m:
        return False
    if state.player.stamina < STAMINA_RESERVE:
        return False
    return True

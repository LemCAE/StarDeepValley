"""D15 L2 natural-farm autonomous planner with safety layer, pause/step/takeover and receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from stardeep.protocol import GameState
from stardeep.skills.daily import game_clock_minutes

PARSNIP_SEED = "(O)472"
PARSNIP_HARVEST = "(O)24"
STAMINA_RESERVE = 20.0
LATEST_RETURN_CLOCK = 2200  # 22:00
SAFETY_MARGIN_MIN = 60


@dataclass
class SafetyDecision:
    option: str
    params: dict[str, Any]
    original_option: str
    safety_interrupted: bool
    safety_reason: str | None
    candidates: list[str]
    masked: dict[str, str]
    attribution: str = "rule_scheduler_d15"


@dataclass
class NaturalFarmState:
    target_plots: list[tuple[int, int]] = field(default_factory=list)
    gift_claimed: bool = False
    retry_counts: dict[str, int] = field(default_factory=dict)
    zero_progress_streak: int = 0
    choices_today: int = 0
    max_return_minutes: int = 120
    paused: bool = False
    step_once_requested: bool = False
    stop_requested: bool = False
    manual_override: bool = False
    takeover_log: list[dict[str, Any]] = field(default_factory=list)
    recent_options: list[dict[str, Any]] = field(default_factory=list)

    def reset_day(self) -> None:
        self.retry_counts.clear()
        self.zero_progress_streak = 0
        self.choices_today = 0

    def record_failure(self, key: str) -> None:
        self.retry_counts[key] = self.retry_counts.get(key, 0) + 1
        self.zero_progress_streak += 1

    def record_progress(self) -> None:
        self.zero_progress_streak = 0


def _count_item(state: GameState, item_id: str) -> int:
    return sum(i.quantity for i in state.player.inventory if i.item_id == item_id)


def find_gift_box_tile(state: GameState) -> tuple[int, int] | None:
    """Locate the starter gift box inside FarmHouse from observed interactables."""
    if not state.map or state.player.location != "FarmHouse":
        return None
    for obj in state.map.interactables:
        oid = (obj.object_id or "").lower()
        name = (obj.name or "").lower()
        if "gift" in name or "chest" in name or oid in ("(bc)1000", "(bc)130"):
            return (obj.tile_x, obj.tile_y)
    return None


def select_next_option(
    state: GameState,
    mem: NaturalFarmState,
    *,
    min_day1_plots: int = 3,
    max_plots: int = 6,
) -> SafetyDecision:
    """Choose the next L2 option using only visible state and an independent safety layer."""
    candidates: list[str] = []
    masked: dict[str, str] = {}
    if state.menu.is_dialogue and not state.menu.is_question:
        return SafetyDecision(
            option="dismiss_dialogue",
            params={},
            original_option="dismiss_dialogue",
            safety_interrupted=False,
            safety_reason=None,
            candidates=["dismiss_dialogue"],
            masked={},
        )
    seeds = _count_item(state, PARSNIP_SEED)
    parsnips = _count_item(state, PARSNIP_HARVEST)
    crops = state.farm.crops if state.farm else []
    ready_crops = [c for c in crops if c.ready_to_harvest and not c.dead]
    unwatered_crops = [c for c in crops if not c.watered and not c.dead and not c.ready_to_harvest]
    is_rain = bool(state.time.is_raining)
    water_left = state.player.water_left if state.player.water_left is not None else 0
    gift_tile = find_gift_box_tile(state) if (not mem.gift_claimed and seeds == 0 and len(crops) == 0) else None

    if gift_tile is not None:
        candidates.append("claim_gift")
    else:
        masked["claim_gift"] = "already_claimed_or_not_visible"

    if ready_crops:
        candidates.append("harvest_crop")
    else:
        masked["harvest_crop"] = "no_ready_crops"

    if parsnips > 0:
        candidates.append("ship_harvest")
    else:
        masked["ship_harvest"] = "no_harvested_parsnip"

    if unwatered_crops and not is_rain:
        if water_left > 0 and state.player.stamina >= STAMINA_RESERVE + 2:
            candidates.append("water_crop")
        elif water_left == 0:
            masked["water_crop"] = "watering_can_empty"
            candidates.append("refill_can")
        else:
            masked["water_crop"] = "low_stamina_reserve"
    elif is_rain and unwatered_crops:
        masked["water_crop"] = "raining_auto_watered"
    else:
        masked["water_crop"] = "no_unwatered_crops"

    if seeds > 0 and len(crops) < max_plots:
        if state.player.stamina >= STAMINA_RESERVE + 6:
            candidates.append("plant_crop")
        else:
            masked["plant_crop"] = "low_stamina_reserve"
    else:
        masked["plant_crop"] = "no_seeds_or_plot_cap"

    if water_left == 0 and state.map and state.map.refill_tiles:
        if "refill_can" not in candidates:
            candidates.append("refill_can")

    candidates.append("return_home_sleep")

    # Apply retry cap per option failure key
    filtered = [c for c in candidates if c == "return_home_sleep" or mem.retry_counts.get(c, 0) < 2]
    for c in candidates:
        if c not in filtered:
            masked[c] = "retry_limit_reached"

    # Priority order (rule scheduler; replaceable by learned L2 policy in S19)
    proposed = "return_home_sleep"
    params: dict[str, Any] = {}
    if "claim_gift" in filtered:
        proposed = "claim_gift"
        params = {"tile": list(gift_tile)} if gift_tile else {}
    elif "harvest_crop" in filtered:
        c = ready_crops[0]
        proposed = "harvest_crop"
        params = {"tile": [c.tile_x, c.tile_y]}
    elif "ship_harvest" in filtered:
        proposed = "ship_harvest"
        params = {"qty": parsnips}
    elif "water_crop" in filtered:
        c = unwatered_crops[0]
        proposed = "water_crop"
        params = {"tile": [c.tile_x, c.tile_y]}
    elif "refill_can" in filtered:
        proposed = "refill_can"
    elif "plant_crop" in filtered:
        proposed = "plant_crop"
        params = {"target_count": max(min_day1_plots, min(max_plots, seeds + len(crops)))}

    # Independent Safety Layer: latest return clock, conservative return margin, zero-progress guard.
    cur_min = game_clock_minutes(state.time.time_of_day)
    latest_min = game_clock_minutes(LATEST_RETURN_CLOCK)
    safety_reason: str | None = None
    if mem.zero_progress_streak >= 3:
        safety_reason = "zero_progress_streak"
    elif cur_min >= latest_min:
        safety_reason = "latest_return_clock"
    elif cur_min >= latest_min - (mem.max_return_minutes + SAFETY_MARGIN_MIN) and proposed != "return_home_sleep":
        if state.player.location != "FarmHouse":
            safety_reason = "conservative_return_margin"

    if safety_reason is not None and proposed != "return_home_sleep":
        return SafetyDecision(
            option="return_home_sleep",
            params={"safety_reason": safety_reason},
            original_option=proposed,
            safety_interrupted=True,
            safety_reason=safety_reason,
            candidates=candidates,
            masked=masked,
        )
    return SafetyDecision(
        option=proposed,
        params=params,
        original_option=proposed,
        safety_interrupted=False,
        safety_reason=None,
        candidates=candidates,
        masked=masked,
    )

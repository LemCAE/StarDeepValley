"""Hierarchical action definitions (A0-A4) with strict admin isolation."""

from __future__ import annotations

from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from stardeep.protocol.version import PROTOCOL_VERSION

FORBIDDEN_AGENT_ACTION_PREFIXES = ("admin.", "cheat.", "env.", "debug.")
FORBIDDEN_AGENT_ACTIONS = frozenset({
    "prepare_farm_trial",
    "set_money",
    "give_item",
    "spawn_item",
    "spawn_monster",
    "set_crop_ready",
    "set_time",
    "set_weather",
    "set_luck",
    "teleport",
    "reset",
    "load_scenario",
    "set_run_mode",
    "advance_to_next_day",
    "new_game",
    "load_save",
    "snapshot_save",
    "lock_admin",
    "open_bobber_calibration",
    "probe_seed_shop",
    "dump_game_data",
    "set_fishing_hold_override",
})


class ActionLevel(str, Enum):
    A0_RAW = "A0"         # key press/hold, mouse, move dir, hold_reel, use_tool
    A1_PRIMITIVE = "A1"   # move_to, interact_tile, select_slot, face, close_menu
    A2_SKILL = "A2"       # fish, till, plant, water, harvest, mine_rock, forage
    A3_TASK = "A3"        # buy_seeds, earn_money_fishing, collect_ore, sleep_next_day
    A4_GOAL = "A4"        # develop_farm, accumulate_gold, advance_mine


class AgentAction(BaseModel):
    """Formal agent action validated to obey game mechanics."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = PROTOCOL_VERSION
    action_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    level: ActionLevel = ActionLevel.A0_RAW
    action_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    repeat_ticks: int = Field(default=1, ge=1, le=600)

    @field_validator("action_type")
    @classmethod
    def validate_legality(cls, value: str) -> str:
        lower = value.strip().lower()
        if not lower:
            raise ValueError("action_type must not be empty")
        if lower in FORBIDDEN_AGENT_ACTIONS or lower.startswith(FORBIDDEN_AGENT_ACTION_PREFIXES):
            raise ValueError(
                f"Action '{value}' is privileged and forbidden on the agent action channel."
            )
        return lower


class AdminCommand(BaseModel):
    """Privileged environment management command (strictly separated from AgentAction)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = PROTOCOL_VERSION
    command_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    command_type: str  # reset | load_scenario | pause | resume | step | set_mode | snapshot
    params: dict[str, Any] = Field(default_factory=dict)


class ActionResult(BaseModel):
    """Execution outcome returned by the game bridge or executor."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = PROTOCOL_VERSION
    action_id: str
    ok: bool = True
    level: ActionLevel = ActionLevel.A0_RAW
    action_type: str
    ticks_elapsed: int = 0
    error_code: str | None = None
    message: str = ""
    emitted_events: list[dict[str, Any]] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)

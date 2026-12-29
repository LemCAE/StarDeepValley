"""Basic A1 operation primitive skills."""

from __future__ import annotations

from typing import Any

from stardeep.protocol import ActionLevel, AgentAction, GameState
from stardeep.skills.base import Skill


class MoveToTileSkill(Skill):
    """Simple Manhattan-step navigation primitive toward a target tile."""

    logical_name = "move_to_tile"
    impl_name = "ManhattanMove"
    level = ActionLevel.A1_PRIMITIVE

    def __init__(self, target_x: int = 0, target_y: int = 0, max_steps: int = 120) -> None:
        self.target_x = target_x
        self.target_y = target_y
        self.max_steps = max_steps
        self._steps = 0

    def reset(self, params: dict[str, Any] | None = None) -> None:
        super().reset(params)
        if params:
            self.target_x = int(params.get("target_x", self.target_x))
            self.target_y = int(params.get("target_y", self.target_y))
            self.max_steps = int(params.get("max_steps", self.max_steps))
        self._steps = 0

    def can_initiate(self, state: GameState) -> bool:
        return state.player.can_move and not state.event.in_event

    def select_action(self, state: GameState) -> AgentAction:
        self._steps += 1
        dx = self.target_x - state.player.tile_x
        dy = self.target_y - state.player.tile_y
        if abs(dx) >= abs(dy):
            direction = 1 if dx > 0 else 3
        else:
            direction = 2 if dy > 0 else 0
        return AgentAction(
            level=ActionLevel.A0_RAW,
            action_type="move",
            params={"direction": direction},
            repeat_ticks=1,
        )

    def is_terminated(self, state: GameState) -> tuple[bool, bool, str]:
        if state.player.tile_x == self.target_x and state.player.tile_y == self.target_y:
            return True, True, "arrived"
        if self._steps >= self.max_steps:
            return True, False, "max_steps_exceeded"
        return False, False, ""


class InteractSkill(Skill):
    logical_name = "interact"
    impl_name = "DirectInteract"
    level = ActionLevel.A1_PRIMITIVE

    def __init__(self) -> None:
        self._done = False

    def reset(self, params: dict[str, Any] | None = None) -> None:
        super().reset(params)
        self._done = False

    def can_initiate(self, state: GameState) -> bool:
        return not state.event.in_event

    def select_action(self, state: GameState) -> AgentAction:
        self._done = True
        return AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="interact", repeat_ticks=1)

    def is_terminated(self, state: GameState) -> tuple[bool, bool, str]:
        return (self._done, True, "interacted") if self._done else (False, False, "")


class CloseMenuSkill(Skill):
    logical_name = "close_menu"
    impl_name = "DefaultCloseMenu"
    level = ActionLevel.A1_PRIMITIVE

    def can_initiate(self, state: GameState) -> bool:
        return state.menu.active_menu is not None

    def select_action(self, state: GameState) -> AgentAction:
        return AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type="close_menu", repeat_ticks=1)

    def is_terminated(self, state: GameState) -> tuple[bool, bool, str]:
        return (True, True, "menu_closed") if state.menu.active_menu is None else (False, False, "")


class UseToolSkill(Skill):
    logical_name = "use_tool"
    impl_name = "SingleToolUse"
    level = ActionLevel.A1_PRIMITIVE

    def __init__(self) -> None:
        self._used = False

    def reset(self, params: dict[str, Any] | None = None) -> None:
        super().reset(params)
        self._used = False

    def can_initiate(self, state: GameState) -> bool:
        return state.player.can_move and state.player.stamina >= 2.0

    def select_action(self, state: GameState) -> AgentAction:
        self._used = True
        return AgentAction(level=ActionLevel.A0_RAW, action_type="use_tool", repeat_ticks=1)

    def is_terminated(self, state: GameState) -> tuple[bool, bool, str]:
        return (self._used, True, "tool_used") if self._used else (False, False, "")

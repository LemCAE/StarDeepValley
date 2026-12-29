"""Swappable composite fishing skill implementations (RuleBased, PD, MLP/PPO interface)."""

from __future__ import annotations

from typing import Any

from stardeep.protocol import ActionLevel, AgentAction, GameState
from stardeep.skills.base import Skill


class BaseFishingSkill(Skill):
    logical_name = "fishing"
    level = ActionLevel.A2_SKILL

    def __init__(self) -> None:
        self._saw_reeling = False
        self._last_progress = 0.0

    def reset(self, params: dict[str, Any] | None = None) -> None:
        super().reset(params)
        self._saw_reeling = False
        self._last_progress = 0.0

    def can_initiate(self, state: GameState) -> bool:
        if state.fishing and state.fishing.reeling:
            return True
        tool = (state.player.active_tool or "").lower()
        return ("rod" in tool or "pole" in tool) and state.player.stamina >= 8.0

    def _decide_hold(self, state: GameState) -> bool:
        raise NotImplementedError

    def select_action(self, state: GameState) -> AgentAction:
        f = state.fishing
        if f is None or (not f.active and not f.reeling):
            return AgentAction(level=ActionLevel.A0_RAW, action_type="cast_rod", repeat_ticks=1)
        if f.reeling:
            self._saw_reeling = True
            self._last_progress = f.distance_from_catching
            hold = bool(self._decide_hold(state))
            return AgentAction(
                level=ActionLevel.A0_RAW,
                action_type="hold_reel",
                params={"hold": hold},
                repeat_ticks=1,
            )
        return AgentAction(level=ActionLevel.A0_RAW, action_type="noop", repeat_ticks=1)

    def is_terminated(self, state: GameState) -> tuple[bool, bool, str]:
        f = state.fishing
        if f is not None and f.reeling:
            self._saw_reeling = True
            self._last_progress = f.distance_from_catching
            return False, False, ""
        if self._saw_reeling and (f is None or not f.reeling):
            caught = self._last_progress >= 0.85 or (f is not None and f.distance_from_catching >= 1.0)
            return True, caught, ("fish_caught" if caught else "fish_escaped")
        return False, False, ""


class RuleBasedFishing(BaseFishingSkill):
    """Simple hysteresis threshold controller tracking the fish center inside the green bar."""

    impl_name = "RuleBasedFishing"
    version = "0.1.0"

    def __init__(self, deadband: float = 4.0) -> None:
        super().__init__()
        self.deadband = deadband

    def _decide_hold(self, state: GameState) -> bool:
        f = state.fishing
        assert f is not None
        bar_center = f.bobber_bar_pos + f.bobber_bar_height * 0.5
        fish_center = f.bobber_pos + 18.0
        # Smaller y means higher on screen; holding pushes bar upward (decreasing y).
        return fish_center < bar_center - self.deadband


class PDFishing(BaseFishingSkill):
    """Proportional-derivative controller reducing overshoot and bottom bounces."""

    impl_name = "PDFishing"
    version = "0.1.0"

    def __init__(self, kp: float = 0.12, kd: float = 1.6) -> None:
        super().__init__()
        self.kp = kp
        self.kd = kd

    def _decide_hold(self, state: GameState) -> bool:
        f = state.fishing
        assert f is not None
        bar_center = f.bobber_bar_pos + f.bobber_bar_height * 0.5
        fish_center = f.bobber_pos + 18.0
        # error < 0 means fish is above bar; speed < 0 means bar is already moving up.
        # Hold (apply negative acceleration) when kp * error - kd * speed < 0.
        error = fish_center - bar_center
        control = self.kp * error - self.kd * f.bobber_bar_speed
        return control < 0.0


class LearnedFishingStub(BaseFishingSkill):
    """Drop-in slot for future MLP / PPO / Transformer fishing policy weights."""

    def __init__(self, impl_name: str = "MLPFishing", model_fn: Any | None = None) -> None:
        super().__init__()
        self.impl_name = impl_name
        self._model_fn = model_fn

    def _decide_hold(self, state: GameState) -> bool:
        if self._model_fn is None:
            raise NotImplementedError(
                f"{self.impl_name} has no loaded policy callable/weights yet."
            )
        return bool(self._model_fn(state))

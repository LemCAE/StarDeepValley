"""Unified StarDeepEnv adapters for Fishing Micro Simulator and Farm Macro Simulator."""

from __future__ import annotations

from typing import Any

import numpy as np

from stardeep.env.base import StarDeepEnv, TimeGranularity
from stardeep.protocol import AgentAction, FishingState, GameState, ObservationScope
from stardeep.sim import FarmMacroSimulator, FishingConfig, FishingMicroSimulator, MacroFarmState


class FishingMicroEnv(StarDeepEnv):
    """Wraps FishingMicroSimulator behind the unified StarDeepEnv interface."""

    granularity = TimeGranularity.TICK

    def __init__(self, config: FishingConfig | None = None, seed: int = 0) -> None:
        self.sim = FishingMicroSimulator(config=config, seed=seed)
        self._last: FishingState = self.sim.state

    def _to_game_state(self, fstate: FishingState) -> GameState:
        return GameState(
            tick=fstate.elapsed_ticks,
            observation_scope=ObservationScope.FISHING,
            fishing=fstate,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[GameState, dict[str, Any]]:
        cfg = options.get("config") if options else None
        fstate = self.sim.reset(seed=seed, config=cfg)
        self._last = fstate
        return self._to_game_state(fstate), {}

    def observe(self) -> GameState:
        return self._to_game_state(self._last)

    def get_action_mask(self) -> np.ndarray:
        return np.array([1, 1], dtype=np.int8)  # [release, hold]

    def step(self, action: int | bool | dict[str, Any] | AgentAction) -> tuple[GameState, float, bool, bool, dict[str, Any]]:
        if isinstance(action, AgentAction):
            if action.action_type != "hold_reel" or action.repeat_ticks != 1:
                raise ValueError("FishingMicroEnv expects a one-tick hold_reel action")
            hold = bool(action.params["hold"])
        elif isinstance(action, dict):
            hold = bool(action.get("hold", False))
        else:
            hold = bool(action)
        fstate, reward, term, trunc, info = self.sim.step(hold)
        self._last = fstate
        info["duration_ticks"] = 1
        return self._to_game_state(fstate), reward, term, trunc, info

    def close(self) -> None:
        pass


class MacroFarmEnv(StarDeepEnv):
    """Wraps FarmMacroSimulator behind the unified StarDeepEnv interface."""

    granularity = TimeGranularity.TASK
    ACTIONS = (
        "buy_seeds",
        "plant_all",
        "water_all",
        "harvest_all",
        "fish_day_block",
        "mine_day_block",
        "sell_all",
        "next_day",
    )

    def __init__(self, seed: int = 42) -> None:
        self.sim = FarmMacroSimulator(seed=seed)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[MacroFarmState, dict[str, Any]]:
        money = int((options or {}).get("initial_money", 500))
        st = self.sim.reset(seed=seed, initial_money=money)
        return st, {"actions": list(self.ACTIONS)}

    def observe(self) -> MacroFarmState:
        return self.sim.state

    def get_action_mask(self) -> np.ndarray:
        s = self.sim.state
        return np.array(
            [
                1 if s.money >= 20 else 0,
                1 if sum(s.seeds.values()) > 0 and s.stamina >= 2 else 0,
                1 if any(not c.watered_today and not c.ready for c in s.crops) else 0,
                1 if any(c.ready for c in s.crops) else 0,
                1 if s.stamina >= 20 else 0,
                1 if s.stamina >= 20 else 0,
                1 if len(s.inventory) > 0 else 0,
                1,
            ],
            dtype=np.int8,
        )

    def step(self, action: str | tuple[str, dict[str, Any]]) -> tuple[MacroFarmState, float, bool, bool, dict[str, Any]]:
        if isinstance(action, tuple):
            atype, params = action
        else:
            atype, params = action, {}
        st, reward, done, info = self.sim.step_action(atype, params)
        info["duration_ticks"] = 1
        return st, reward, done, False, info

    def close(self) -> None:
        pass

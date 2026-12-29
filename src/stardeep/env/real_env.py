"""Real game environment adapter over StarDeepBridgeClient."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from stardeep.client import StarDeepBridgeClient
from stardeep.env.base import StarDeepEnv, TimeGranularity
from stardeep.protocol import AgentAction, GameState, ObservationScope, RunMode
from stardeep.recording import TrajectoryHeader, TrajectoryRecorder, TrajectoryStep
from stardeep.reward import EvaluationMetrics, RewardCalculator


class RealStardewEnv(StarDeepEnv):
    """Connects to real Stardew Valley via SMAPI bridge (or loopback mock server)."""

    def __init__(
        self,
        client: StarDeepBridgeClient,
        *,
        scope: ObservationScope = ObservationScope.COMPACT,
        granularity: TimeGranularity = TimeGranularity.ACTION,
        reward_calculator: RewardCalculator | None = None,
        recorder: TrajectoryRecorder | None = None,
        max_steps: int = 10000,
    ) -> None:
        self.client = client
        self.scope = scope
        self.granularity = granularity
        self.reward_calculator = reward_calculator or RewardCalculator()
        self.recorder = recorder
        self.max_steps = max_steps
        self._last_state: GameState | None = None
        self._episode_id = 0
        self._step_index = 0
        self.eval_metrics = EvaluationMetrics()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[GameState, dict[str, Any]]:
        if not self.client.connected:
            self.client.connect()
        opts = options or {}
        scenario = str(opts.get("scenario", "spring_day1_standard"))
        reset_info: dict[str, Any] = {}
        if opts.get("call_bridge_reset", True):
            reset_info = self.client.reset(scenario=scenario)
        if opts.get("mode"):
            self.client.set_mode(RunMode(str(opts["mode"])))
        state = self.client.get_state(self.scope)
        self._last_state = state
        self._episode_id += 1
        self._step_index = 0
        assets = self.reward_calculator.valuator.evaluate(state)
        self.eval_metrics = EvaluationMetrics(net_worth_start=assets.total_net_worth, net_worth_end=assets.total_net_worth)
        return state, {"reset_info": reset_info, "episode_id": self._episode_id}

    def observe(self) -> GameState:
        state = self.client.get_state(self.scope)
        self._last_state = state
        return state

    def get_action_mask(self) -> np.ndarray:
        """Basic legal mask for [noop, move, use_tool, interact, cast_rod, hold_reel]."""
        state = self._last_state or self.observe()
        can_act = state.player.can_move and not state.event.in_event
        in_bar = bool(state.fishing and state.fishing.reeling)
        has_rod = bool(state.player.active_tool and "rod" in state.player.active_tool.lower() or (state.player.active_tool and "pole" in state.player.active_tool.lower()))
        return np.array(
            [
                1,
                1 if can_act and not in_bar else 0,
                1 if can_act and not in_bar else 0,
                1 if can_act and not in_bar else 0,
                1 if can_act and has_rod and not in_bar else 0,
                1 if in_bar else 0,
            ],
            dtype=np.int8,
        )

    def step(self, action: AgentAction) -> tuple[GameState, float, bool, bool, dict[str, Any]]:
        t0 = time.perf_counter()
        prev_state = self._last_state or self.observe()
        self.client.recent_events.clear()
        result = self.client.submit_action(action)
        # MockBridge advances inside submit_action. SMAPI queues inputs only.
        gated = prev_state.paused and not self.client.bridge_info.get("is_mock")
        if gated:
            self.client.step_ticks(action.repeat_ticks)
        deadline = time.monotonic() + self.client.timeout
        next_state = self.client.get_state(self.scope)
        target = prev_state.tick + (action.repeat_ticks if gated else 1)
        while next_state.tick < target:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Bridge stalled at tick {next_state.tick}, expected {target}")
            next_state = self.client.get_state(self.scope)
        if gated and next_state.tick != target:
            raise RuntimeError(f"Step drift: expected {target}, observed {next_state.tick}")
        events = [e.model_dump(mode="json") for e in self.client.recent_events]

        duration_ticks = next_state.tick - prev_state.tick
        reward, components = self.reward_calculator.compute(
            prev_state,
            next_state,
            action_ok=result.ok,
            events=events,
            duration_ticks=duration_ticks,
        )

        self._step_index += 1
        self._last_state = next_state
        wall_ms = (time.perf_counter() - t0) * 1000.0

        # Update separate evaluation metrics
        assets_end = self.reward_calculator.valuator.evaluate(next_state)
        self.eval_metrics.net_worth_end = assets_end.total_net_worth
        self.eval_metrics.realized_cash_gain += next_state.player.money - prev_state.player.money
        self.eval_metrics.stamina_spent += max(0.0, prev_state.player.stamina - next_state.player.stamina)
        self.eval_metrics.total_ticks += duration_ticks
        if not result.ok:
            self.eval_metrics.invalid_actions += 1
        self.eval_metrics.fish_caught += sum(1 for e in events if e.get("event_type") == "fish_caught")

        terminated = bool(prev_state.fishing and prev_state.fishing.reeling and (not next_state.fishing or not next_state.fishing.reeling))
        truncated = not terminated and self._step_index >= self.max_steps

        if self.recorder is not None:
            self.recorder.record(
                TrajectoryStep(
                    episode_id=self._episode_id,
                    step_index=self._step_index,
                    tick=next_state.tick,
                    duration_ticks=duration_ticks,
                    state=prev_state.model_dump(mode="json"),
                    action=action.model_dump(mode="json"),
                    reward=reward,
                    reward_components=components,
                    next_state=next_state.model_dump(mode="json"),
                    terminated=terminated,
                    truncated=truncated,
                    events=events,
                    outcome="fish_caught" if any(e.get("event_type") == "fish_caught" for e in events) else None,
                    wall_time_ms=round(wall_ms, 3),
                )
            )

        info = {
            "action_result": result.model_dump(mode="json"),
            "reward_components": components,
            "duration_ticks": duration_ticks,
            "events": events,
            "wall_time_ms": round(wall_ms, 3),
            "eval_metrics": self.eval_metrics.to_dict(),
        }
        return next_state, reward, terminated, truncated, info

    def pause(self) -> None:
        self.client.pause()

    def resume(self) -> None:
        self.client.resume()

    def close(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
        self.client.close()

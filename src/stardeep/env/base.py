"""Unified Gymnasium-compatible environment abstraction and multi-granularity support."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class TimeGranularity(str, Enum):
    TICK = "tick"
    ACTION = "action"
    SKILL = "skill"
    TASK = "task"
    HOUR = "hour"
    DAY = "day"


@dataclass
class SMDPTransition:
    """Tracks multi-step skill/task execution duration and cumulative reward."""

    duration_ticks: int = 0
    cumulative_reward: float = 0.0
    discounted_reward: float = 0.0
    gamma: float = 0.99
    sub_steps: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def add(self, reward: float, ticks: int = 1, events: list[dict[str, Any]] | None = None) -> None:
        self.discounted_reward += (self.gamma ** self.duration_ticks) * reward
        self.cumulative_reward += reward
        self.duration_ticks += max(0, ticks)
        self.sub_steps += 1
        if events:
            self.events.extend(events)


class StarDeepEnv(ABC):
    """Consistent lifecycle & experiment interface across real, micro, and macro envs."""

    granularity: TimeGranularity = TimeGranularity.ACTION

    @abstractmethod
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]: ...

    @abstractmethod
    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]: ...

    @abstractmethod
    def observe(self) -> Any: ...

    def get_action_mask(self) -> np.ndarray | None:
        """Optional legal action mask for constrained RL / search."""
        return None

    def pause(self) -> None:
        pass

    def resume(self) -> None:
        pass

    @abstractmethod
    def close(self) -> None: ...

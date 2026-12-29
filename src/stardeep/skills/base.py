"""Options Framework skill interface and swappable SkillRegistry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from stardeep.protocol import ActionLevel, AgentAction, GameState


@dataclass
class SkillStatus:
    skill_name: str
    impl_name: str
    ticks_executed: int = 0
    done: bool = False
    succeeded: bool = False
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class Skill(ABC):
    """Reusable option/skill with initiation set, policy, and termination condition."""

    logical_name: str = "unnamed"
    impl_name: str = "base"
    version: str = "0.1.0"
    level: ActionLevel = ActionLevel.A2_SKILL

    def reset(self, params: dict[str, Any] | None = None) -> None:
        self._params = dict(params or {})

    @abstractmethod
    def can_initiate(self, state: GameState) -> bool: ...

    @abstractmethod
    def select_action(self, state: GameState) -> AgentAction: ...

    @abstractmethod
    def is_terminated(self, state: GameState) -> tuple[bool, bool, str]:
        """Return (terminated, succeeded, reason)."""


class SkillRegistry:
    """Allows hot-swapping skill implementations without touching upper-layer task code."""

    def __init__(self) -> None:
        self._implementations: dict[str, dict[str, Skill]] = {}
        self._active: dict[str, str] = {}

    def register(self, skill: Skill, *, set_active: bool = False) -> None:
        bucket = self._implementations.setdefault(skill.logical_name, {})
        bucket[skill.impl_name] = skill
        if set_active or skill.logical_name not in self._active:
            self._active[skill.logical_name] = skill.impl_name

    def select_active(self, logical_name: str, impl_name: str) -> Skill:
        bucket = self._implementations.get(logical_name)
        if not bucket or impl_name not in bucket:
            raise KeyError(f"Skill '{logical_name}' implementation '{impl_name}' is not registered.")
        self._active[logical_name] = impl_name
        return bucket[impl_name]

    def get(self, logical_name: str, impl_name: str | None = None) -> Skill:
        bucket = self._implementations.get(logical_name)
        if not bucket:
            raise KeyError(f"Skill '{logical_name}' is not registered.")
        chosen = impl_name or self._active[logical_name]
        if chosen not in bucket:
            raise KeyError(f"Implementation '{chosen}' not found for skill '{logical_name}'.")
        return bucket[chosen]

    def list_skills(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "active": self._active.get(name),
                "implementations": sorted(impls.keys()),
            }
            for name, impls in sorted(self._implementations.items())
        }

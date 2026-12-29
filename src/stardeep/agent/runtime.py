"""Pluggable 4-layer Agent Runtime (Strategic / Task / Skill / Execution).

Supports:
- Swappable rule or learned policies at every layer.
- Zero dependency on any LLM or external API.
- Task preconditions, execution, termination, interruption, and replanning.
- Goal passing downward and structured result feedback upward.
- Manual override & pause/resume hooks for monitoring UI.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from stardeep.env.base import StarDeepEnv
from stardeep.protocol import ActionLevel, AgentAction, GameState
from stardeep.skills import Skill, SkillRegistry


@dataclass
class GoalSpec:
    goal_id: str
    goal_type: str
    priority: int = 1
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSpec:
    task_id: str
    skill_name: str
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    max_ticks: int = 2000
    retry_limit: int = 1


@dataclass
class TaskOutcome:
    task_id: str
    skill_name: str
    impl_name: str
    succeeded: bool
    ticks_elapsed: int
    cumulative_reward: float
    reason: str
    interrupted: bool = False


class StrategicPolicy(ABC):
    """Layer 4: selects long-term goals based on current state and feedback."""

    @abstractmethod
    def choose_goal(self, state: GameState, history: list[TaskOutcome]) -> GoalSpec: ...


class TaskPlanner(ABC):
    """Layer 3: decomposes a strategic goal into executable tasks."""

    @abstractmethod
    def plan_next_task(self, state: GameState, goal: GoalSpec, history: list[TaskOutcome]) -> TaskSpec | None: ...


class FixedGoalStrategy(StrategicPolicy):
    def __init__(self, goal_type: str = "accumulate_gold", params: dict[str, Any] | None = None) -> None:
        self.goal_type = goal_type
        self.params = dict(params or {})

    def choose_goal(self, state: GameState, history: list[TaskOutcome]) -> GoalSpec:
        return GoalSpec(goal_id=f"goal_{self.goal_type}", goal_type=self.goal_type, params=self.params)


class SingleSkillTaskPlanner(TaskPlanner):
    """Runs a specified logical skill N times; upper layer never names the concrete implementation."""

    def __init__(self, skill_name: str = "fishing", target_runs: int = 1, max_ticks: int = 2000) -> None:
        self.skill_name = skill_name
        self.target_runs = target_runs
        self.max_ticks = max_ticks

    def plan_next_task(self, state: GameState, goal: GoalSpec, history: list[TaskOutcome]) -> TaskSpec | None:
        if len(history) >= self.target_runs:
            return None
        return TaskSpec(
            task_id=f"{self.skill_name}_{len(history) + 1}",
            skill_name=self.skill_name,
            description=f"Execute skill '{self.skill_name}' run {len(history) + 1}/{self.target_runs}",
            max_ticks=self.max_ticks,
        )


class AgentRuntime:
    """Orchestrates Strategic -> Task -> Skill -> Execution loop cleanly."""

    def __init__(
        self,
        env: StarDeepEnv,
        skills: SkillRegistry,
        strategy: StrategicPolicy | None = None,
        planner: TaskPlanner | None = None,
    ) -> None:
        self.env = env
        self.skills = skills
        self.strategy = strategy or FixedGoalStrategy()
        self.planner = planner or SingleSkillTaskPlanner()

        self.paused = False
        self.manual_override = False
        self.current_goal: GoalSpec | None = None
        self.current_task: TaskSpec | None = None
        self.active_skill: Skill | None = None
        self.history: list[TaskOutcome] = []
        self.last_state: GameState | None = None
        self._manual_queue: list[AgentAction] = []

    def queue_manual_action(self, action: AgentAction) -> None:
        self._manual_queue.append(action)

    def interrupt(self) -> None:
        self.active_skill = None
        self.current_task = None

    def run_episode(self, *, reset_env: bool = True, seed: int | None = None) -> list[TaskOutcome]:
        if reset_env:
            state, _ = self.env.reset(seed=seed)
        else:
            state = self.env.observe()
        self.last_state = state
        self.history.clear()
        self.current_goal = self.strategy.choose_goal(state, self.history)

        while True:
            if self.paused:
                break
            task = self.planner.plan_next_task(state, self.current_goal, self.history)
            if task is None:
                break
            self.current_task = task
            outcome, state = self._execute_task(task, state)
            self.history.append(outcome)
            self.last_state = state
            if outcome.interrupted:
                break
        self.current_task = None
        self.active_skill = None
        return list(self.history)

    def _execute_task(self, task: TaskSpec, state: GameState) -> tuple[TaskOutcome, GameState]:
        skill = self.skills.get(task.skill_name)
        self.active_skill = skill
        skill.reset(task.params)

        if not skill.can_initiate(state):
            return (
                TaskOutcome(
                    task_id=task.task_id,
                    skill_name=skill.logical_name,
                    impl_name=skill.impl_name,
                    succeeded=False,
                    ticks_elapsed=0,
                    cumulative_reward=0.0,
                    reason="precondition_failed",
                ),
                state,
            )

        ticks = 0
        total_reward = 0.0
        reason = "max_ticks_reached"
        succeeded = False

        while ticks < task.max_ticks:
            if self.paused:
                return (
                    TaskOutcome(
                        task_id=task.task_id,
                        skill_name=skill.logical_name,
                        impl_name=skill.impl_name,
                        succeeded=False,
                        ticks_elapsed=ticks,
                        cumulative_reward=total_reward,
                        reason="paused",
                        interrupted=True,
                    ),
                    state,
                )

            if self.manual_override and self._manual_queue:
                action = self._manual_queue.pop(0)
            else:
                action = skill.select_action(state)

            state, reward, terminated, truncated, info = self.env.step(action)
            self.last_state = state
            step_ticks = int(info.get("duration_ticks", 1))
            ticks += max(1, step_ticks)
            total_reward += float(reward)

            skill_done, skill_ok, skill_reason = skill.is_terminated(state)
            if skill_done:
                succeeded = skill_ok
                reason = skill_reason
                break
            if terminated or truncated:
                succeeded = bool(info.get("caught", skill_ok))
                reason = "env_terminated" if terminated else "env_truncated"
                break

        return (
            TaskOutcome(
                task_id=task.task_id,
                skill_name=skill.logical_name,
                impl_name=skill.impl_name,
                succeeded=succeeded,
                ticks_elapsed=ticks,
                cumulative_reward=round(total_reward, 4),
                reason=reason,
            ),
            state,
        )

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "paused": self.paused,
            "manual_override": self.manual_override,
            "current_goal": self.current_goal.goal_type if self.current_goal else None,
            "current_task": self.current_task.task_id if self.current_task else None,
            "active_skill": self.active_skill.logical_name if self.active_skill else None,
            "active_impl": self.active_skill.impl_name if self.active_skill else None,
            "registered_skills": self.skills.list_skills(),
            "completed_tasks": len(self.history),
        }

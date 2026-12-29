"""Versioned JSONL trajectory recorder, reader, and analyzer."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Iterator
from uuid import uuid4

import orjson
from pydantic import BaseModel, ConfigDict, Field

from stardeep.protocol import PROTOCOL_VERSION


class TrajectoryHeader(BaseModel):
    model_config = ConfigDict(extra="ignore")

    record_type: str = "header"
    schema_version: str = PROTOCOL_VERSION
    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    created_at: float = Field(default_factory=time.time)
    env_name: str = "stardeep"
    env_config: dict[str, Any] = Field(default_factory=dict)
    policy_name: str = "unknown"
    policy_version: str = "0.1.0"
    trajectory_source: str = "rule"  # expert | human | rule | learned
    seed: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrajectoryStep(BaseModel):
    model_config = ConfigDict(extra="ignore")

    record_type: str = "step"
    episode_id: int = 0
    step_index: int = 0
    tick: int = 0
    duration_ticks: int = 1
    state: dict[str, Any]
    action: dict[str, Any]
    reward: float = 0.0
    reward_components: dict[str, float] = Field(default_factory=dict)
    next_state: dict[str, Any]
    terminated: bool = False
    truncated: bool = False
    events: list[dict[str, Any]] = Field(default_factory=list)
    skill_name: str | None = None
    task_name: str | None = None
    outcome: str | None = None
    wall_time_ms: float = 0.0


class TrajectoryRecorder:
    """Streams versioned trajectory records to JSONL decoupled from training."""

    def __init__(
        self,
        output_path: str | Path,
        header: TrajectoryHeader | None = None,
        flush_every: int = 25,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.header = header or TrajectoryHeader()
        self.flush_every = max(1, flush_every)
        self._fp = self.output_path.open("wb")
        self._count = 0
        self._write_line(self.header.model_dump(mode="json"))

    def _write_line(self, payload: dict[str, Any]) -> None:
        self._fp.write(orjson.dumps(payload) + b"\n")

    def record(self, step: TrajectoryStep) -> None:
        self._write_line(step.model_dump(mode="json"))
        self._count += 1
        if self._count % self.flush_every == 0:
            self._fp.flush()

    def close(self) -> Path:
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()
        return self.output_path

    def __enter__(self) -> "TrajectoryRecorder":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class TrajectoryReader:
    """Reads header and replays steps from a JSONL trajectory file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read_header(self) -> TrajectoryHeader:
        with self.path.open("rb") as fp:
            first = fp.readline()
            if not first:
                raise ValueError(f"Empty trajectory file: {self.path}")
            return TrajectoryHeader.model_validate(orjson.loads(first))

    def iter_steps(self) -> Iterator[TrajectoryStep]:
        with self.path.open("rb") as fp:
            for line in fp:
                if not line.strip():
                    continue
                data = orjson.loads(line)
                if data.get("record_type") == "step":
                    yield TrajectoryStep.model_validate(data)


def analyze_trajectory(path: str | Path) -> dict[str, Any]:
    """Compute summary statistics for a recorded trajectory JSONL file."""
    reader = TrajectoryReader(path)
    header = reader.read_header()
    steps = list(reader.iter_steps())
    total_reward = sum(s.reward for s in steps)
    total_ticks = sum(s.duration_ticks for s in steps)
    total_wall_ms = sum(s.wall_time_ms for s in steps)
    action_counts: dict[str, int] = {}
    outcomes: dict[str, int] = {}
    skills: dict[str, int] = {}
    episodes = set()
    for s in steps:
        episodes.add(s.episode_id)
        atype = str(s.action.get("action_type", "unknown"))
        action_counts[atype] = action_counts.get(atype, 0) + 1
        if s.outcome:
            outcomes[s.outcome] = outcomes.get(s.outcome, 0) + 1
        if s.skill_name:
            skills[s.skill_name] = skills.get(s.skill_name, 0) + 1
    return {
        "path": str(path),
        "run_id": header.run_id,
        "schema_version": header.schema_version,
        "policy_name": header.policy_name,
        "policy_version": header.policy_version,
        "trajectory_source": header.trajectory_source,
        "seed": header.seed,
        "episodes": len(episodes),
        "num_steps": len(steps),
        "total_duration_ticks": total_ticks,
        "total_reward": round(total_reward, 4),
        "mean_reward_per_step": round(total_reward / max(1, len(steps)), 4),
        "total_wall_time_ms": round(total_wall_ms, 2),
        "action_counts": action_counts,
        "skills": skills,
        "outcomes": outcomes,
    }

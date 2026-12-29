"""Dataset reader & batch sampler for recorded JSONL expert/rule/real trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from stardeep.recording import TrajectoryReader, TrajectoryStep


class TrajectoryDataset:
    """Loads one or more JSONL trajectory files into memory arrays for BC / offline RL."""

    def __init__(
        self,
        paths: list[str | Path],
        *,
        obs_fn: Callable[[dict[str, Any]], list[float]],
        action_fn: Callable[[dict[str, Any]], int | float | list[float]],
    ) -> None:
        obs_list: list[list[float]] = []
        next_obs_list: list[list[float]] = []
        act_list: list[Any] = []
        rew_list: list[float] = []
        done_list: list[bool] = []
        self.headers: list[dict[str, Any]] = []

        for p in paths:
            reader = TrajectoryReader(p)
            self.headers.append(reader.read_header().model_dump(mode="json"))
            for step in reader.iter_steps():
                obs_list.append(obs_fn(step.state))
                next_obs_list.append(obs_fn(step.next_state))
                act_list.append(action_fn(step.action))
                rew_list.append(float(step.reward))
                done_list.append(bool(step.terminated or step.truncated))

        self.obs = np.asarray(obs_list, dtype=np.float32)
        self.next_obs = np.asarray(next_obs_list, dtype=np.float32)
        self.actions = np.asarray(act_list)
        self.rewards = np.asarray(rew_list, dtype=np.float32)
        self.dones = np.asarray(done_list, dtype=np.bool_)

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    def iter_batches(
        self,
        batch_size: int = 128,
        *,
        shuffle: bool = True,
        seed: int = 0,
    ) -> Iterator[dict[str, np.ndarray]]:
        n = len(self)
        if n == 0:
            return
        idx = np.arange(n)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(idx)
        for start in range(0, n, batch_size):
            sl = idx[start : start + batch_size]
            yield {
                "obs": self.obs[sl],
                "actions": self.actions[sl],
                "rewards": self.rewards[sl],
                "next_obs": self.next_obs[sl],
                "dones": self.dones[sl],
            }


def extract_fishing_obs_from_dict(state_dict: dict[str, Any]) -> list[float]:
    f = state_dict.get("fishing") or {}
    bar_h = max(1.0, float(f.get("bobber_bar_height", 96)))
    max_bar = max(1.0, 568.0 - bar_h)
    bar_pos = float(f.get("bobber_bar_pos", 0.0))
    fish_pos = float(f.get("bobber_pos", 0.0))
    bar_center = bar_pos + 0.5 * bar_h
    fish_center = fish_pos + 18.0
    return [
        fish_pos / 532.0,
        bar_pos / max_bar,
        float(f.get("bobber_bar_speed", 0.0)) / 10.0,
        (fish_center - bar_center) / 568.0,
        float(f.get("distance_from_catching", 0.0)),
        1.0 if f.get("bobber_in_bar", False) else 0.0,
    ]


def extract_fishing_action_from_dict(action_dict: dict[str, Any]) -> int:
    params = action_dict.get("params") or {}
    return 1 if params.get("hold", False) else 0

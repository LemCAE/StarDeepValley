"""Gymnasium-compatible environment wrappers for FishingMicroSimulator and VectorizedFishingSim."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from stardeep.ml.model_hub import fishing_state_to_obs
from stardeep.sim import FishingConfig, FishingMicroSimulator, VectorizedFishingSim


class GymFishingEnv(gym.Env[np.ndarray, int]):
    """Standard Gymnasium single-env wrapper for FishingMicroSimulator."""

    metadata = {"render_modes": []}

    def __init__(self, config: FishingConfig | None = None, seed: int = 0) -> None:
        super().__init__()
        self.sim = FishingMicroSimulator(config=config, seed=seed)
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)  # 0=release, 1=hold

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        cfg = options.get("config") if options else None
        st = self.sim.reset(seed=seed, config=cfg)
        return np.asarray(fishing_state_to_obs(st), dtype=np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        st, reward, term, trunc, info = self.sim.step(bool(action))
        return np.asarray(fishing_state_to_obs(st), dtype=np.float32), float(reward), term, trunc, info


class GymVectorFishingEnv:
    """High-throughput NumPy vectorized fishing environment with canonical 6-dim observations."""

    def __init__(self, num_envs: int = 256, config: FishingConfig | None = None, seed: int = 0) -> None:
        self.sim = VectorizedFishingSim(num_envs=num_envs, config=config, seed=seed)
        self.num_envs = num_envs
        self.single_observation_space = spaces.Box(low=-2.0, high=2.0, shape=(6,), dtype=np.float32)
        self.single_action_space = spaces.Discrete(2)

    def _obs6(self) -> np.ndarray:
        s = self.sim
        bar_center = s.bar_pos + 0.5 * s.bar_height
        fish_center = s.fish_pos + 18.0
        in_bar = ((fish_center >= s.bar_pos) & (fish_center <= s.bar_pos + s.bar_height)).astype(np.float32)
        return np.stack(
            [
                s.fish_pos / 532.0,
                s.bar_pos / max(1.0, s.max_bar),
                s.bar_speed / 10.0,
                (fish_center - bar_center) / 568.0,
                s.progress,
                in_bar,
            ],
            axis=1,
        ).astype(np.float32)

    def reset(self) -> np.ndarray:
        self.sim.reset()
        return self._obs6()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _, rew, term, trunc = self.sim.step(actions)
        return self._obs6(), rew, term, trunc

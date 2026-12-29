"""Empirical 32-tick fish motion model trained on complete live-game episodes."""
from __future__ import annotations

import numpy as np

from stardeep.sim.fishing_micro import FISH_MAX_POS, VectorizedFishingSim

BLOCK = 32


def history(y, v, v8):
    return np.stack(((y - 266.) / 60., v / 2., v8 / 2.), axis=-1)


def windows(path):
    """Return features at t and relative displacements t+1 ... t+32, within one episode."""
    path = np.asarray(path, dtype=np.float64)
    t = np.arange(8, len(path) - BLOCK)
    if not len(t):
        raise ValueError("No complete motion window")
    x = history(path[t], path[t] - path[t-1], (path[t] - path[t-8]) / 8)
    moves = np.lib.stride_tricks.sliding_window_view(path, BLOCK + 1)[8:]
    return x, moves[:, 1:] - moves[:, :1]


class MotionBank:
    """Sample displacement blocks by approximate nearest neighbour or unconditionally."""

    def __init__(self, paths):
        self.openings = np.stack([path[:BLOCK+1] for path in paths])
        if not np.all(self.openings[:, 0] == 508.):
            raise ValueError("Expected traces starting at 508 px after fade-in")
        self.x, self.moves = [np.concatenate(group) for group in zip(*(windows(p) for p in paths))]

    def nearest(self, x, rng, candidates=64):
        # Draw a shortlist per lane. Selection uses only past motion.
        ids = rng.integers(len(self.x), size=(len(x), candidates))
        diff = self.x[ids] - x[:, None, :]
        index = np.einsum("ijk,ijk->ij", diff, diff).argmin(axis=1)
        return self.moves[ids[np.arange(len(x)), index]]

    def generate(self, n, steps, rng, matched):
        if steps < BLOCK:
            raise ValueError("At least one opening block is required")
        result = np.empty((n, steps+1))
        result[:, :BLOCK+1] = self.openings[rng.integers(len(self.openings), size=n)]
        for t in range(BLOCK, steps, BLOCK):
            y = result[:, t]
            x = history(y, y - result[:, t-1], (y - result[:, t-8]) / 8)
            moves = self.nearest(x, rng, 64 if matched else 1)
            size = min(BLOCK, steps-t)
            result[:, t+1:t+size+1] = np.clip(y[:, None] + moves[:, :size], 0., FISH_MAX_POS)
        return result


class PathFishingSim(VectorizedFishingSim):
    """First-episode evaluation only. Generated trajectories are private to the simulator."""

    def __init__(self, paths, config, lanes, seed):
        if paths.shape != (len(lanes), config.max_ticks + 1) or not (paths[:, 0] == 508.).all():
            raise ValueError("Paths must cover the whole evaluation horizon from 508 px")
        self._paths = paths
        super().__init__(len(lanes), config=config, lanes=lanes, seed=seed, bottom_start=True)

    def reset(self):
        self._step_index = 0
        return super().reset()

    def _update_fish(self):
        self._step_index += 1
        # Parent auto-resets completed lanes in place, so never alias the stored path.
        self.fish_pos = self._paths[:, self._step_index].copy()

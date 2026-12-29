"""High-speed Fishing BobberBar Micro Simulator (single + vectorized NumPy).

Models Stardew Valley 1.6 BobberBar vertical track mechanics:
- Track height: 568 px, bar pos is clamped to [0, 568 - bar_height].
- Holding button applies upward acceleration; releasing applies downward gravity.
- Both boundaries reflect velocity. Fish motion is an approximation.
- Fish moves across [0, 532] with mixed / dart / smooth / sink / floater motion types.
- Catch progress starts at 0.3, increases when fish is inside bar, decays otherwise.

Note: exact SDV 1.6.15 constants should be verified against real logged BobberBar
trajectories using `validate_against_trajectory()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from stardeep.protocol import FishingState
from stardeep.sim.fishing_calibration import contact

TRACK_HEIGHT = 568.0
FISH_MAX_POS = 532.0
FISH_HALF_HEIGHT = 18.0
BAR_UP_ACCEL = -0.25          # Exact SDV 1.6.15 IL constant (px / tick^2, negative = up)
BAR_GRAVITY = 0.25            # Exact SDV 1.6.15 IL constant (positive = down)
BAR_IN_BAR_ACCEL_SCALE = 0.6  # Exact SDV 1.6.15 IL: if (bobberInBar) gravity *= 0.6f
BAR_BOUNCE_FACTOR = -(2.0 / 3.0)  # Exact SDV 1.6.15 IL: -speed * 2f / 3f on BOTH top & bottom
BAR_DRAG_WHEN_PRESSING = 1.0  # SDV 1.6.15 applies no multiplicative velocity drag
BAR_STOP_THRESHOLD = 0.0
PROGRESS_GAIN_PER_TICK = 0.002
PROGRESS_LOSS_PER_TICK = 0.003
MIN_PROGRESS_INITIAL = 0.3


@dataclass
class FishingConfig:
    fishing_level: int = 0
    difficulty: float = 45.0
    motion_type: str = "mixed"      # mixed | dart | smooth | sink | floater
    fish_id: str = "Sunfish"
    treasure_chance: float = 0.15
    max_ticks: int = 1800
    trap_bobber: bool = False
    cork_bobber: bool = False
    bar_up_accel: float = BAR_UP_ACCEL
    bar_gravity: float = BAR_GRAVITY
    progress_gain: float = PROGRESS_GAIN_PER_TICK
    progress_loss: float = PROGRESS_LOSS_PER_TICK
    calibrated_contact: bool = False  # F05, fixed before independent validation

    @property
    def bar_height(self) -> int:
        base = 96 + self.fishing_level * 8
        if self.cork_bobber:
            base += 24
        return int(min(220, base))


class FishingMicroSimulator:
    """Single-instance fast fishing minigame simulator matching GameState.fishing."""

    def __init__(self, config: FishingConfig | None = None, seed: int = 0) -> None:
        self.config = config or FishingConfig()
        self.rng = np.random.default_rng(seed)
        self.state = FishingState()
        self._fish_speed = 0.0
        self._fish_target = 260.0
        self._fish_accel = 0.0
        self._floater_sink_accel = 0.0
        self._ticks = 0
        self._done = False
        self._caught = False
        self.reset(seed=seed)

    def reset(self, *, seed: int | None = None, config: FishingConfig | None = None) -> FishingState:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if config is not None:
            self.config = config
        bh = self.config.bar_height
        max_bar = TRACK_HEIGHT - bh
        self._ticks = 0
        self._done = False
        self._caught = False
        self._fish_speed = 0.0
        self._fish_accel = 0.0
        self._floater_sink_accel = 0.0
        start_fish = float(self.rng.uniform(80.0, FISH_MAX_POS - 80.0))
        self._fish_target = float(self.rng.uniform(40.0, FISH_MAX_POS - 40.0))
        has_treasure = bool(self.rng.random() < self.config.treasure_chance)
        self.state = FishingState(
            active=True,
            casting=False,
            nibbling=False,
            reeling=True,
            bobber_pos=start_fish,
            bobber_bar_pos=max_bar,
            bobber_bar_height=bh,
            bobber_bar_speed=0.0,
            distance_from_catching=MIN_PROGRESS_INITIAL,
            bobber_in_bar=(contact(start_fish, max_bar, bh) if self.config.calibrated_contact
                           else max_bar <= start_fish + FISH_HALF_HEIGHT <= TRACK_HEIGHT),
            fish_id=self.config.fish_id,
            fish_name=self.config.fish_id,
            difficulty=self.config.difficulty,
            motion_type=self.config.motion_type,
            treasure_present=has_treasure,
            treasure_pos=float(self.rng.uniform(40.0, FISH_MAX_POS - 40.0)) if has_treasure else 0.0,
            treasure_catch_level=0.0,
            treasure_caught=False,
            perfect=True,
            elapsed_ticks=0,
        )
        return self.state.model_copy(deep=True)

    def _update_fish(self) -> None:
        s = self.state
        diff = self.config.difficulty
        mt = self.config.motion_type
        move_prob = diff * (1.0 / 20.0) if mt == "dart" else diff * (1.0 / 35.0)
        if abs(s.bobber_pos - self._fish_target) < 8.0 or self.rng.random() < move_prob * 0.015:
            scale = 1.0 if mt != "dart" else 1.4
            delta = float(self.rng.uniform(-99.0, 99.0)) * (diff / 100.0 + 0.35) * scale
            self._fish_target = float(np.clip(s.bobber_pos + delta, 0.0, FISH_MAX_POS))

        if mt == "smooth":
            distance = self._fish_target - s.bobber_pos
            self._fish_speed += (distance - self._fish_speed) * 0.04
        elif mt in ("sink", "sinker"):
            self._floater_sink_accel = min(0.08, self._floater_sink_accel + 0.01)
            self._fish_speed += self._floater_sink_accel + (self._fish_target - s.bobber_pos) * 0.015
        elif mt == "floater":
            self._floater_sink_accel = max(-0.08, self._floater_sink_accel - 0.01)
            self._fish_speed += self._floater_sink_accel + (self._fish_target - s.bobber_pos) * 0.015
        else:  # mixed | dart
            distance = self._fish_target - s.bobber_pos
            self._fish_accel = (distance * 0.025) if mt == "dart" else (distance * 0.015)
            self._fish_speed += self._fish_accel

        max_spd = 2.0 + diff / 18.0
        self._fish_speed = float(np.clip(self._fish_speed * 0.92, -max_spd, max_spd))
        s.bobber_pos = float(np.clip(s.bobber_pos + self._fish_speed, 0.0, FISH_MAX_POS))

    def step(self, hold_button: bool) -> tuple[FishingState, float, bool, bool, dict[str, Any]]:
        """Advance exactly 1 game tick (1/60s)."""
        if self._done:
            return self.state.model_copy(deep=True), 0.0, True, False, {"caught": self._caught, "already_done": True}

        s = self.state
        prev_progress = s.distance_from_catching
        max_bar = TRACK_HEIGHT - s.bobber_bar_height

        # Update bobber bar kinematics (exact SDV 1.6.15 IL)
        pull = self.config.bar_up_accel if hold_button else self.config.bar_gravity
        if hold_button and pull < 0.0 and (s.bobber_bar_pos == 0.0 or s.bobber_bar_pos == max_bar):
            s.bobber_bar_speed = 0.0

        if self.config.calibrated_contact:
            self._update_fish()
            in_bar = contact(s.bobber_pos, s.bobber_bar_pos, s.bobber_bar_height)
        else:
            in_bar = s.bobber_bar_pos <= s.bobber_pos + FISH_HALF_HEIGHT <= s.bobber_bar_pos + s.bobber_bar_height
        if in_bar:
            pull *= BAR_IN_BAR_ACCEL_SCALE

        s.bobber_bar_speed += pull
        s.bobber_bar_pos += s.bobber_bar_speed

        if s.bobber_bar_pos > max_bar:
            s.bobber_bar_pos = max_bar
            s.bobber_bar_speed *= BAR_BOUNCE_FACTOR
        elif s.bobber_bar_pos < 0.0:
            s.bobber_bar_pos = 0.0
            s.bobber_bar_speed *= BAR_BOUNCE_FACTOR

        bar_top = s.bobber_bar_pos
        bar_bot = bar_top + s.bobber_bar_height
        if not self.config.calibrated_contact:
            self._update_fish()
            in_bar = bar_top <= s.bobber_pos + FISH_HALF_HEIGHT <= bar_bot
        s.bobber_in_bar = in_bar

        if in_bar:
            s.distance_from_catching = min(1.0, s.distance_from_catching + self.config.progress_gain)
        else:
            loss = self.config.progress_loss * (0.66 if self.config.trap_bobber else 1.0)
            s.distance_from_catching = max(0.0, s.distance_from_catching - loss)
            s.perfect = False

        # Treasure check (optional secondary objective)
        if s.treasure_present and not s.treasure_caught:
            if bar_top <= s.treasure_pos + 12.0 <= bar_bot:
                s.treasure_catch_level = min(1.0, s.treasure_catch_level + 0.0135)
                if s.treasure_catch_level >= 1.0:
                    s.treasure_caught = True
            else:
                s.treasure_catch_level = max(0.0, s.treasure_catch_level - 0.01)

        self._ticks += 1
        s.elapsed_ticks = self._ticks

        reward = (s.distance_from_catching - prev_progress) * 10.0
        terminated = False
        truncated = False
        if s.distance_from_catching >= 1.0:
            terminated = True
            self._done = True
            self._caught = True
            s.active = False
            s.reeling = False
            reward += 5.0 + (2.0 if s.perfect else 0.0)
        elif s.distance_from_catching <= 0.0:
            terminated = True
            self._done = True
            self._caught = False
            s.active = False
            s.reeling = False
            reward -= 5.0
        elif self._ticks >= self.config.max_ticks:
            truncated = True
            self._done = True
            self._caught = False
            s.active = False
            s.reeling = False

        info = {
            "caught": self._caught,
            "perfect": s.perfect,
            "bobber_in_bar": in_bar,
            "treasure_caught": s.treasure_caught,
            "elapsed_ticks": self._ticks,
        }
        return s.model_copy(deep=True), float(reward), terminated, truncated, info


class VectorizedFishingSim:
    """Batch-vectorized fishing simulator for high-throughput offline RL experiments."""

    def __init__(self, num_envs: int = 64, config: FishingConfig | None = None, seed: int = 0,
                 *, lanes: list[tuple[float, str, int]] | None = None,
                 bottom_start: bool = False) -> None:
        """Optional per-lane (difficulty, motion, level). Other mechanics are shared.

        Movement draws are independent of auto-resets. Fixed seed and lane layout
        therefore give paired fish paths up to the first terminal for each policy.
        """
        self.num_envs = num_envs
        self.config = cfg = config or FishingConfig()
        self.rng, self.reset_rng = np.random.default_rng(seed).spawn(2)
        self.bottom_start = bottom_start
        if lanes is None:
            lanes = [(cfg.difficulty, cfg.motion_type, cfg.fishing_level)] * num_envs
        if len(lanes) != num_envs:
            raise ValueError("Expected one configuration per lane")
        diff, motion, levels = map(np.asarray, zip(*lanes))
        if not np.isin(motion, ["mixed", "dart", "smooth", "sink", "sinker", "floater"]).all():
            raise ValueError("Unsupported fish motion")
        self.bar_height = np.minimum(220., 96. + levels * 8 + 24 * cfg.cork_bobber)
        self.max_bar = TRACK_HEIGHT - self.bar_height
        dart = motion == "dart"
        self.retarget_prob = diff * np.where(dart, 1 / 20, 1 / 35) * 0.015
        self.scale = (diff / 100 + 0.35) * np.where(dart, 1.4, 1.)
        self.spring = np.where(dart, 0.025, 0.015)
        self.smooth = motion == "smooth"
        self.drift = np.where(np.isin(motion, ["sink", "sinker"]), 1., np.where(motion == "floater", -1., 0.))
        self.speed_cap = 2. + diff / 18.
        self.reset()

    def reset(self) -> np.ndarray:
        n = self.num_envs
        self.bar_pos = self.max_bar.copy()
        self.bar_speed = np.zeros(n)
        self.fish_pos = self.reset_rng.uniform(80., FISH_MAX_POS - 80., size=n)
        if self.bottom_start:
            self.fish_pos.fill(508.)
        self.fish_speed = np.zeros(n)
        self.fish_target = self.reset_rng.uniform(40., FISH_MAX_POS - 40., size=n)
        self.progress = np.full(n, MIN_PROGRESS_INITIAL)
        self.ticks = np.zeros(n, dtype=np.int32)
        self.perfect = np.ones(n, dtype=bool)
        self.in_bar = self._contact()
        return self._obs()

    def _contact(self):
        if self.config.calibrated_contact:
            return contact(self.fish_pos, self.bar_pos, self.bar_height)
        center = self.fish_pos + FISH_HALF_HEIGHT
        return (center >= self.bar_pos) & (center <= self.bar_pos + self.bar_height)

    def obs6(self) -> np.ndarray:
        error = self.fish_pos + FISH_HALF_HEIGHT - (self.bar_pos + self.bar_height * 0.5)
        return np.stack([self.fish_pos / FISH_MAX_POS, self.bar_pos / self.max_bar,
                         self.bar_speed / 10., error / TRACK_HEIGHT, self.progress, self.in_bar], axis=1).astype(np.float32)

    def _obs(self) -> np.ndarray:
        return np.stack(
            [
                self.fish_pos / FISH_MAX_POS,
                self.bar_pos / self.max_bar,
                self.bar_speed / 10.0,
                self.progress,
            ],
            axis=1,
        ).astype(np.float32)

    def _update_fish(self) -> None:
        # Same transition law as the scalar simulator, with fixed draws per lane.
        offset = self.fish_target - self.fish_pos
        retarget = (np.abs(offset) < 8.) | (self.rng.random(self.num_envs) < self.retarget_prob)
        delta = self.rng.uniform(-99., 99., size=self.num_envs) * self.scale
        self.fish_target = np.where(retarget, np.clip(self.fish_pos + delta, 0., FISH_MAX_POS), self.fish_target)
        offset = self.fish_target - self.fish_pos
        drift = self.drift * np.minimum(0.08, (self.ticks + 1) * 0.01)
        accel = np.where(self.smooth, (offset - self.fish_speed) * 0.04, self.spring * offset + drift)
        self.fish_speed = np.clip((self.fish_speed + accel) * 0.92, -self.speed_cap, self.speed_cap)
        self.fish_pos = np.clip(self.fish_pos + self.fish_speed, 0., FISH_MAX_POS)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """actions: bool/int array of shape (num_envs,), 1=hold, 0=release."""
        # Update bobber bar kinematics (exact SDV 1.6.15 IL)
        hold = np.asarray(actions, dtype=bool)
        if hold.shape != (self.num_envs,):
            raise ValueError("Expected one action per lane")
        pull = np.where(hold, self.config.bar_up_accel, self.config.bar_gravity)
        at_wall = (self.bar_pos == 0.0) | (self.bar_pos == self.max_bar)
        self.bar_speed = np.where(hold & (pull < 0.0) & at_wall, 0.0, self.bar_speed)

        if self.config.calibrated_contact:
            self._update_fish()
        pre_in_bar = self._contact()
        pull = np.where(pre_in_bar, pull * BAR_IN_BAR_ACCEL_SCALE, pull)

        self.bar_speed = self.bar_speed + pull
        self.bar_pos += self.bar_speed

        hit_bottom = self.bar_pos > self.max_bar
        self.bar_pos = np.where(hit_bottom, self.max_bar, self.bar_pos)
        self.bar_speed = np.where(hit_bottom, self.bar_speed * BAR_BOUNCE_FACTOR, self.bar_speed)

        hit_top = self.bar_pos < 0.0
        self.bar_pos = np.where(hit_top, 0.0, self.bar_pos)
        self.bar_speed = np.where(hit_top, self.bar_speed * BAR_BOUNCE_FACTOR, self.bar_speed)

        if self.config.calibrated_contact:
            in_bar = pre_in_bar
        else:
            self._update_fish()
            in_bar = self._contact()
        self.in_bar = in_bar.copy()
        prev_prog = self.progress.copy()
        loss = self.config.progress_loss * (0.66 if self.config.trap_bobber else 1.0)
        self.progress = np.clip(
            self.progress + np.where(in_bar, self.config.progress_gain, -loss),
            0.0,
            1.0,
        )
        self.ticks += 1

        won = self.progress >= 1.0
        lost = self.progress <= 0.0
        self.perfect &= in_bar
        truncated = (self.ticks >= self.config.max_ticks) & ~(won | lost)
        self.last_caught = won
        self.last_in_bar = in_bar
        done = won | lost | truncated
        rewards = (self.progress - prev_prog) * 10.0 + np.where(won, 5.0 + 2.0 * self.perfect, 0.0) - np.where(lost, 5.0, 0.0)

        # Auto-reset finished lanes
        if np.any(done):
            idx = np.where(done)[0]
            self.bar_pos[idx] = self.max_bar[idx]
            self.perfect[idx] = True
            self.bar_speed[idx] = 0.0
            self.fish_pos[idx] = 508. if self.bottom_start else self.reset_rng.uniform(80., FISH_MAX_POS - 80., size=len(idx))
            self.fish_speed[idx] = 0.0
            self.fish_target[idx] = self.reset_rng.uniform(40., FISH_MAX_POS - 40., size=len(idx))
            self.progress[idx] = MIN_PROGRESS_INITIAL
            self.ticks[idx] = 0
            self.in_bar[idx] = self._contact()[idx]

        return self._obs(), rewards.astype(np.float32), won | lost, truncated


def validate_against_trajectory(
    real_ticks: list[dict[str, Any]],
    config: FishingConfig | None = None,
) -> dict[str, float]:
    """Compare simulated bar kinematics against a recorded real-game BobberBar trace.

    Each entry in real_ticks should contain:
    `bobber_bar_pos`, `bobber_bar_speed`, `hold` (bool), and optionally `bobber_in_bar` (bool).
    """
    cfg = config or FishingConfig()
    if len(real_ticks) < 2:
        return {"samples": 0, "pos_mae": 0.0, "speed_mae": 0.0}

    max_bar = TRACK_HEIGHT - cfg.bar_height
    pos_errors = []
    spd_errors = []
    for t0, t1 in zip(real_ticks[:-1], real_ticks[1:]):
        hold = bool(t0.get("hold", False))
        spd = float(t0["bobber_bar_speed"])
        pos = float(t0["bobber_bar_pos"])
        in_bar = bool(t0.get("bobber_in_bar", False))
        pull = cfg.bar_up_accel if hold else cfg.bar_gravity
        if hold and pull < 0.0 and (pos == 0.0 or pos == max_bar):
            spd = 0.0
        if in_bar:
            pull *= BAR_IN_BAR_ACCEL_SCALE
        spd += pull
        pos += spd
        if pos > max_bar:
            pos = max_bar
            spd *= BAR_BOUNCE_FACTOR
        elif pos < 0.0:
            pos = 0.0
            spd *= BAR_BOUNCE_FACTOR
        pos_errors.append(abs(pos - float(t1["bobber_bar_pos"])))
        spd_errors.append(abs(spd - float(t1["bobber_bar_speed"])))

    return {
        "samples": len(pos_errors),
        "pos_mae": round(float(np.mean(pos_errors)), 4),
        "speed_mae": round(float(np.mean(spd_errors)), 4),
        "pos_max_err": round(float(np.max(pos_errors)), 4),
    }

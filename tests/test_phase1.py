"""Contracts used by the Phase 1 fishing experiments."""
from unittest.mock import Mock

import numpy as np
import pytest

from stardeep.env import FishingMicroEnv, RealStardewEnv
from stardeep.env.base import SMDPTransition
from stardeep.ml import fishing_state_to_obs
from stardeep.protocol import ActionResult, AgentAction, FishingState, GameState, ObservationScope
from stardeep.sim import FishingConfig, FishingMicroSimulator, VectorizedFishingSim
from stardeep.skills import PDFishing


class FixedDraw:
    def random(self, *args):
        return 0.99

    def uniform(self, *args, **kwargs):
        return 47.


@pytest.mark.parametrize("motion", ["mixed", "dart", "smooth", "sink", "sinker", "floater"])
@pytest.mark.parametrize("calibrated", [False, True])
def test_vector_matches_scalar_given_same_fish_draws(motion, calibrated):
    cfg = FishingConfig(fishing_level=5, motion_type=motion, difficulty=75, treasure_chance=0,
                        calibrated_contact=calibrated)
    scalar = FishingMicroSimulator(cfg, seed=23)
    vec = VectorizedFishingSim(1, cfg, seed=80)
    vec.fish_pos[0] = scalar.state.bobber_pos
    vec.fish_target[0] = scalar._fish_target
    vec.in_bar[0] = scalar.state.bobber_in_bar
    scalar.rng = vec.rng = FixedDraw()
    for t in range(400):
        np.testing.assert_allclose(vec.obs6()[0], fishing_state_to_obs(scalar.state), atol=1e-6)
        hold = 30 <= t % 90 < 78
        _, r, term, trunc, info = scalar.step(hold)
        _, rewards, ends, cuts = vec.step([hold])
        assert (ends[0], cuts[0], vec.last_caught[0]) == (term, trunc, info["caught"])
        assert rewards[0] == pytest.approx(r)
        if term or trunc:
            break


def test_pairing_survives_other_lane_resets():
    left, right = [VectorizedFishingSim(2, seed=77) for _ in range(2)]
    left.progress[0] = .001
    for _ in range(80):
        left.step([True, False])
        right.step([False, False])
        assert left.fish_pos[1] == right.fish_pos[1]
    assert left.ticks[0] != right.ticks[0]


def test_terminal_precedence_perfect_and_reset():
    sim = VectorizedFishingSim(2, FishingConfig(max_ticks=1, progress_gain=.8), seed=42)
    sim.fish_pos[:] = [508, 100]
    _, reward, term, trunc = sim.step([False, True])
    assert term.tolist() == [True, False]
    assert trunc.tolist() == [False, True]
    assert reward[0] == pytest.approx(14)
    assert sim.last_caught.tolist() == [True, False]
    assert sim.ticks.tolist() == [0, 0]


def test_release_action_and_no_false_success():
    env = FishingMicroEnv()
    env.reset(seed=9)
    state, *_ = env.step(AgentAction(action_type="hold_reel", params={"hold": False}))
    assert state.fishing.bobber_bar_pos == 472.
    pd = PDFishing()
    pd.select_action(GameState(fishing=FishingState(active=True, reeling=True, distance_from_catching=.99)))
    assert pd.is_terminated(GameState())[1] is False


def test_gated_ticks_must_finish_before_observation():
    client = Mock(bridge_info={}, timeout=1, recent_events=[])
    client.submit_action.return_value = ActionResult(action_id="x", action_type="noop", ticks_elapsed=1)
    client.get_state.side_effect = [GameState(tick=t) for t in (10, 10, 11, 13, 15)]
    env = RealStardewEnv(client)
    env.observe()
    st, _, _, _, info = env.step(AgentAction(action_type="noop", repeat_ticks=3))
    client.step_ticks.assert_called_once_with(3)
    assert st.tick == 13 and info["duration_ticks"] == 3
    with pytest.raises(RuntimeError, match="drift"):
        env.step(AgentAction(action_type="noop"))


def test_discount_and_privileged_metadata():
    segment = SMDPTransition(gamma=.9)
    segment.add(4, ticks=3)
    segment.add(5, ticks=2)
    assert segment.duration_ticks == 5
    assert segment.discounted_reward == pytest.approx(4 + .9**3 * 5)
    state = GameState(metadata={"rng_internal": 1, "nested": [{"future_events": [2]}]})
    assert state.project(ObservationScope.FULL).metadata == {"nested": [{}]}

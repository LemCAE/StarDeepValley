"""F07 motion contracts."""
import numpy as np
import pytest
from stardeep.sim import FishingConfig
from stardeep.sim.fish_motion import MotionBank, PathFishingSim, windows


def test_motion_window_has_no_future_or_episode_leak():
    original = np.arange(81, dtype=float)
    changed = original.copy()
    changed[9:] += 100
    x,y = windows(original)
    alt_x,alt_y = windows(changed)
    np.testing.assert_array_equal(x[0],alt_x[0])
    np.testing.assert_array_equal(y[0],[*range(1,33)])
    assert alt_y[0,0] == y[0,0]+100
    bank = MotionBank([508-original,508-2*original])
    assert set(bank.moves[:, -1]) == {-32., -64.}
    assert len(bank.x) == 2*(len(original)-40)


@pytest.mark.parametrize("matched", [True,False])
def test_motion_sampling_and_reset(matched):
    bank = MotionBank([np.linspace(508,0,161),np.linspace(508,532,161)])
    paths = bank.generate(8,101,np.random.default_rng(4),matched)
    assert paths.shape == (8,102) and (paths >= 0).all() and (paths <= 532).all()
    np.testing.assert_array_equal(paths,bank.generate(8,101,np.random.default_rng(4),matched))
    saved = paths.copy()
    sim = PathFishingSim(paths,FishingConfig(max_ticks=101,calibrated_contact=True),[(45,"mixed",3)]*8,42)
    sim.progress[0] = .999
    sim.step(np.zeros(8))
    np.testing.assert_array_equal(paths,saved)
    assert sim.ticks[0]==0
    sim.reset()
    sim.step(np.ones(8))
    np.testing.assert_array_equal(sim.fish_pos,paths[:,1])

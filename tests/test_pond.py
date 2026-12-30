"""K09–K12. No installation or experiment directory required."""
from itertools import product

import numpy as np
import pytest
import torch

from stardeep.ml.pond import PondPolicy,choose,features,teacher
from stardeep.sim.pond import AREA,CELLS,ROCKS,POND,STEPS,Board,State,duration,walk
from stardeep.skills.pond import PondJob,obstacles
from stardeep.protocol import GameState,FarmState
from stardeep.protocol.states import ItemStack,MapState


def board(water=1,budget=480,cap=4):
    return Board((63,32),((63,30),(64,30),(64,31),(68,28),(68,30),(68,31)),
                 (1,0,3,0,1,0),budget,cap,water,True)


def test_all_stances_and_collision_detour():
    for src,dst in product(CELLS+[POND],repeat=2):
        x,y = src
        for d,n in walk(src,dst,ROCKS):
            for _ in range(n):
                x += STEPS[d][0]
                y += STEPS[d][1]
                assert (x,y) in AREA-ROCKS
        assert (x,y)==dst
    assert duration((64,30),POND,ROCKS)==151
    assert duration((64,30),POND,frozenset())==102
    assert duration(POND,(64,30),ROCKS)==186
    with pytest.raises(ValueError):
        walk((62,30),(65,30),ROCKS)


def test_remaining_water_and_reserved_stamina():
    b = board()
    p,s = b.problem(1.),State.start(b)
    first = s.take(p,2)
    assert first.water==0 and first.cap==3 and first.legal(p)==[6]
    fresh = first.take(p,6)
    assert fresh.water==40 and fresh.cap==3 and 6 not in fresh.left
    assert not State((1,6),0,500,0,2).legal(p)
    assert not State((1,6),0,55,1,0).legal(p)
    assert not State((1,),0,500,1,0).legal(p)


def recursive(p,s):
    values = {}
    for j in s.legal(p):
        tail = recursive(p,s.take(p,j))
        values[j] = 10000*p.prizes[j]-p.times[s.pos,j]+max([0,*tail.values()])
    return values


@pytest.mark.parametrize("water,cap,budget",[(1,3,320),(2,6,640),(40,4,480)])
def test_action_values_against_independent_recursion(water,cap,budget):
    b = board(water,budget,cap)
    for a in (0.,.5,1.):
        p,s = b.problem(a),State.start(b)
        expect = np.full(7,-np.inf)
        for j,value in recursive(p,s).items():
            expect[j] = value
        np.testing.assert_array_equal(teacher(p,s),expect)


def test_changing_the_goal_can_change_optimal_workload():
    b = board(budget=320,cap=3)
    scores = []
    for alpha in (0.,1.):
        p,s = b.problem(alpha),State.start(b)
        path = []
        while (j:=choose(p,s,"exact")) is not None:
            s = s.take(p,j)
            path.append(j)
        scores.append((b.cap-s.cap,p.margins[path].sum()))
    assert scores==[(2,45),(1,95)]


def test_goal_blinding_and_candidate_order():
    b = board()
    s = State.start(b)
    inputs = [tuple(torch.from_numpy(v[None]) for v in features(b.problem(a),s)) for a in (0.,1.)]
    blind = PondPolicy(True)
    torch.testing.assert_close(blind(*inputs[0]),blind(*inputs[1]))
    x,edge = inputs[1]
    model = PondPolicy()
    perm = [6,5,0,1,4,2,3]
    torch.testing.assert_close(model(x,edge)[:,perm],model(x[:,perm],edge[:,perm][:,:,perm]))


def test_refill_requires_observed_water_and_skill_waits_for_animation():
    grid = MapState(origin_x=62,origin_y=28,width=9,height=5,passable_grid=[[1]*9 for _ in range(5)])
    s = GameState(farm=FarmState(),map=grid)
    s.player.water_left = 0
    s.player.inventory = [ItemStack(slot=2,item_id="(T)WateringCan",name="Can")]
    s.player.tile_x,s.player.tile_y = POND
    s.player.facing = 1
    s.player.current_tool_index = 2
    job = PondJob()
    job.reset(dict(stance=POND))
    assert not job.can_initiate(s)
    s.map.refill_tiles.append((70,30))
    assert not obstacles(s) and job.can_initiate(s)
    assert job.select_action(s).repeat_ticks==42
    s.player.water_left = 40
    s.player.using_tool = True
    assert not job.is_terminated(s)[0]
    s.player.using_tool = False
    assert job.is_terminated(s)==(True,True,"refilled")

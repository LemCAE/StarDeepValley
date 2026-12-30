from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
import torch

from stardeep.ml.field_route import RouteValue, remaining_costs, routes
from stardeep.protocol import AgentAction, FarmState, GameState
from stardeep.protocol.states import CropState, ItemStack
from stardeep.skills import ParsnipPlot, create_default_registry
from stardeep.skills.farming import CAN, HOE, SEED


def test_paths_and_labels_against_permutation_search():
    points = np.array([[[4,5],[2,3],[1,3],[4,4],[1,2]],[[0,1],[1,2],[0,0],[3,3],[4,4]]])
    start = (0,0)
    costs = remaining_costs(points)
    for batch,field in enumerate(points):
        for j in range(5):
            best = min(np.abs(np.diff(field[list(order)],axis=0)).sum()
                       for order in permutations(range(5)) if order[0]==j)
            assert costs[batch,j]==best
    for method in ("row","snake","exact","nearest","graph"):
        order,d = routes(points,start,method,RouteValue())
        np.testing.assert_array_equal(np.sort(order,1),np.tile(np.arange(5),(2,1)))
        best = (costs+np.abs(points-start).sum(2)).min(1)
        assert (d>=best).all()
        if method=="exact":
            np.testing.assert_array_equal(best,d)


def test_graph_invariance_and_centering():
    net = RouteValue()
    x = torch.randn(3,6,2)
    perm = torch.randperm(6)
    torch.testing.assert_close(net(x[:,perm]+20),net(x)[:,perm])
    torch.testing.assert_close(net(x).mean(1),torch.zeros(3))


def initial():
    s = GameState(farm=FarmState())
    s.player.x,s.player.y = 64,144
    s.player.water_left = 5
    s.player.facing = 0
    s.player.inventory = [ItemStack(item_id=item,name=item,slot=i)
                          for i,item in enumerate((HOE,SEED,CAN))]
    return s


def test_plot_resumes_after_interrupt_and_waits_for_actual_outcome():
    target = (1,1)
    skill = create_default_registry().get("parsnip_plot")
    s = initial()
    assert not skill.can_initiate(s)
    skill.reset({"target":target})
    assert skill.can_initiate(s) and skill.select_action(s).action_type=="use_tool"
    assert not skill.is_terminated(s)[0]
    s.farm.tilled_tiles.append(target)
    resumed = ParsnipPlot(target)
    assert resumed.select_action(s).params=={"slot":1}
    s.player.current_tool_index = 1
    assert resumed.select_action(s).action_type=="plant_seed"
    s.farm.crops.append(CropState(tile_x=1,tile_y=1,crop_id="24",name="Parsnip"))
    s.player.inventory.pop(1)
    final = ParsnipPlot(target)
    assert final.can_initiate(s) and final.select_action(s).params=={"slot":2}
    s.farm.crops[0].watered = True
    assert not final.is_terminated(s)[0]
    s.farm.watered_tiles.append(target)
    assert final.is_terminated(s)==(True,True,"watered_crop")


def test_plot_abort_and_resource_guards():
    s = initial()
    skill = ParsnipPlot((1,1))
    s.player.water_left = 0
    assert not skill.can_initiate(s)
    s.player.water_left = 2
    skill.select_action(s)
    skill.select_action(s)
    assert skill.is_terminated(s)==(True,False,"failed_till")
    s.farm.crops.append(CropState(tile_x=1,tile_y=1,crop_id="190",name="Other"))
    assert skill.is_terminated(s)==(True,False,"occupied")
    with pytest.raises(ValueError):
        AgentAction(action_type="prepare_farm_trial")


def test_budget_counts_tool_time_and_avoids_an_unnecessary_turn():
    from stardeep.agent.field_planner import FieldPlanner

    planner = FieldPlanner("nearest")
    assert planner.choose((0,0),[(0,-1)],89)==((0,-1),89)
    assert planner.choose((0,0),[(0,1)],89) is None
    assert planner.choose((0,0),[(0,1)],90)==((0,1),90)
    assert planner.choose((0,0),[(0,0)],77)==((0,0),77)
    assert planner.choose((0,0),[],100) is None
    # A short detour west would preclude completing the pair to the east.
    points = [(-1,0),(1,0),(2,0)]
    assert planner.choose((0,0),points,180)==((-1,0),90)
    assert FieldPlanner("exhaustive").choose((0,0),points,180)==((1,0),90)


def test_task_planner_uses_history_and_observed_completion():
    from stardeep.agent import GoalSpec, TaskOutcome
    from stardeep.agent.field_planner import FieldPlanner

    planner = FieldPlanner("nearest")
    s = initial()
    s.player.tile_x,s.player.tile_y = 1,2
    goal = GoalSpec("field","plant_batch",params=dict(ticks=166,plots=[(1,1),(2,1)]))
    assert planner.plan_next_task(s,goal,[]).params["target"]==(1,1)
    s.farm.tilled_tiles.append((1,1))
    assert planner.plan_next_task(s,goal,[]).params["target"]==(2,1)
    history = [TaskOutcome("p","parsnip_plot","test",True,77,0.,"done")]
    assert planner.plan_next_task(s,goal,history) is None


def test_partial_teacher_and_deadline_reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from field_objective import omit_two, predictions, START, BUDGET, FieldPlanner, simulate

    xy = np.array([[[55,20],[60,20],[59,21],[56,24],[55,23],[58,22],[60,22],[61,23]]])
    partial = omit_two(xy)[0]
    for j in range(8):
        tail = [i for i in range(8) if i!=j]
        best = min(np.abs(np.diff(xy[0,[j,*ids]],axis=0)).sum()
                   for ids in permutations(tail,5))
        assert partial[j]==best
    group = list(map(tuple,xy[0].tolist()))
    best = simulate(FieldPlanner("exhaustive"),group)
    # 6 stops need 462 fixed ticks and at most six turns. At most 11 walking tiles fit.
    assert BUDGET==600
    assert (best["count"]==6)==((partial+np.abs(xy[0]-START).sum(1)).min()<=11)
    simple = simulate(FieldPlanner("nearest"),group)
    _,counts,ticks = predictions(xy,"nearest")
    assert (counts[0],ticks[0])==(simple["count"],simple["ticks"])

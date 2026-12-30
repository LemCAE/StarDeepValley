"""Replan a batch of plots at option boundaries on clear level farmland."""
from functools import lru_cache
from itertools import permutations

import numpy as np

from stardeep.agent.runtime import TaskPlanner, TaskSpec
from stardeep.ml.field_route import routes
from stardeep.skills.farming import plot_phase, seed_count


def travel_cost(start, end):
    """Ticks for a complete new plot. Coordinates are the plots, one tile north of stances."""
    dx = end[...,0]-start[...,0]
    dy = end[...,1]-start[...,1]
    # Walk x then y. A final northward step already faces the target.
    turn = (dy>0) | ((dy==0) & (dx!=0))
    return 77+12*(abs(dx)+abs(dy))+turn


@lru_cache(maxsize=8)
def orders(n):
    if n>8:
        raise ValueError("The exhaustive budget reference supports at most 8 plots")
    return np.array(list(permutations(range(n))))


def best_prefix(start, points, budget):
    """Maximize completed plots, then minimize elapsed ticks. For tiny benchmark sets only."""
    perms = orders(len(points))
    first = travel_cost(start,points)
    pair = travel_cost(points[:,None],points[None,:])
    times = np.column_stack((first[perms[:,0]],pair[perms[:,:-1],perms[:,1:]])).cumsum(1)
    done = (times<=budget).sum(1)
    k = done.max()
    if not k:
        return None
    return int(perms[np.where(done==k,times[:,k-1],np.inf).argmin(),0])


class FieldPlanner(TaskPlanner):
    """The budget is a planning constraint. Do not interrupt a tool swing on overrun."""

    def __init__(self, method, model=None):
        if method not in ("nearest","graph","shortlist","exhaustive"):
            raise ValueError(method)
        if method in ("graph","shortlist") and model is None:
            raise ValueError("Expected frozen route network")
        self.method,self.model = method,model

    def choose(self, start, points, budget):
        if not len(points) or budget<77:
            return None
        xy = np.asarray(sorted(points))
        pos = np.asarray(start)
        if self.method=="exhaustive":
            idx = best_prefix(pos,xy,budget)
            if idx is None:
                return None
        elif self.method=="nearest":
            idx = np.abs(xy-pos).sum(1).argmin()
        else:
            if self.method=="shortlist":
                # First stop can be underfoot. Each additional stop requires at least one move.
                count = (budget+12)//89
                nearest = np.argsort(np.abs(xy-pos).sum(1),kind="stable")[:count]
                xy = xy[np.sort(nearest)]
            idx = routes(xy[None],pos,"graph",self.model)[0][0,0]
        duration = int(travel_cost(pos,xy[idx]))
        if duration>budget:
            return None
        return tuple(xy[idx].tolist()),duration

    def plan_next_task(self,state,goal,history):
        if goal.goal_type!="plant_batch" or (history and not history[-1].succeeded):
            return None
        p = state.player
        if (not state.farm or p.location!="Farm" or p.stamina<4 or seed_count(state)<1
                or (p.water_left or 0)<1):
            return None
        left = goal.params["ticks"]-sum(o.ticks_elapsed for o in history)
        plots = [tuple(t) for t in goal.params["plots"] if plot_phase(state,tuple(t))=="till"]
        choice = self.choose((p.tile_x,p.tile_y-1),plots,left)
        if not choice:
            return None
        tile,estimate = choice
        return TaskSpec(f"plot_{len(history)+1}","parsnip_plot",
                        params=dict(target=tile,estimated_ticks=estimate),max_ticks=360)

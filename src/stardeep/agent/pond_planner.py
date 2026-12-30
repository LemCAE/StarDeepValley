"""K11. Replan from observed resources and completed options, not simulated outcomes."""
from stardeep.agent.runtime import TaskPlanner,TaskSpec
from stardeep.ml.pond import choose
from stardeep.sim.pond import POND,RESERVE,ROCKS,State
from stardeep.skills.pond import obstacles,seed_stocks


class PondPlanner(TaskPlanner):
    def __init__(self,method,model=None):
        self.method = method
        self.model = model
        self.decisions = []

    def plan_next_task(self,state,goal,history):
        if goal.goal_type!="pond_orders" or (history and not history[-1].succeeded):
            return None
        b = goal.params["board"]
        p = state.player
        if (p.location!="Farm" or not state.map or not state.farm or p.water_left is None
                or obstacles(state)!=(ROCKS if b.rocks else frozenset())):
            return None
        sites = b.sites+(POND,b.start)
        pos = self.decisions[-1]["job"] if history else 7
        if (p.tile_x,p.tile_y)!=sites[pos] or (70,30) not in state.map.refill_tiles:
            return None
        stocks = seed_stocks(state)
        used = {d["job"] for d in self.decisions}
        left = [i for i,site in enumerate(b.sites)
                if i not in used and stocks[b.crops[i]] and (site[0],site[1]-1) not in state.farm.tilled_tiles]
        if b.water<40 and 6 not in used and p.water_left<40:
            left.append(6)
        remaining = b.ticks-sum(h.ticks_elapsed for h in history)
        s = State(tuple(left),pos,remaining,int((p.stamina-RESERVE)//4),p.water_left)
        problem = b.problem(goal.params["alpha"])
        j = choose(problem,s,self.method,self.model)
        if j is None:
            return None
        self.decisions.append(dict(job=j,expected=int(problem.times[pos,j]),remaining=remaining,
                                   water=s.water,cap=s.cap,legal=s.legal(problem)))
        return TaskSpec(f"pond_{len(history)}","pond_job",max_ticks=360,
                        params=dict(stance=sites[j],crop=None if j==6 else b.crops[j]))

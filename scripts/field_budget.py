"""K07. Deploy a replanning TaskPlanner under an explicit elapsed-tick budget."""
import argparse
from dataclasses import asdict
import json
import time

import numpy as np
import torch

from field_route import ROOT, RUNS, START, ModelHub, RouteValue, layouts
from field_live import isolated, AdminCommand, AgentAction, ObservationScope, RealStardewEnv
from field_live import prepare, controls, snapshot
from stardeep.agent import AgentRuntime, FixedGoalStrategy
from stardeep.agent.field_planner import FieldPlanner
from stardeep.skills import create_default_registry
from stardeep.env.base import SMDPTransition

BUDGET = 600
METHODS = ("nearest","graph","shortlist","exhaustive")


def samples(split):
    grid = [(x,y) for x in range(55,62) for y in range(20,25)]
    used = {tuple(map(tuple,group.tolist())) for group in layouts("eight")}
    for name,seed,size in (("offline",140007,512),("live",140008,32),("pilot",140009,2)):
        rng = np.random.default_rng(seed)
        groups = []
        while len(groups)<size:
            group = tuple(sorted(grid[j] for j in rng.choice(len(grid),8,replace=False)))
            if group not in used:
                used.add(group)
                groups.append(group)
        if name==split:
            return groups
    raise ValueError(split)


def simulate(planner,group):
    elapsed = 0
    pos = START
    stops = []
    remaining = list(group)
    while remaining:
        choice = planner.choose(pos,remaining,BUDGET-elapsed)
        if choice is None:
            break
        pos,cost = choice
        remaining.remove(pos)
        elapsed += cost
        stops.append(pos)
    return dict(stops=stops,ticks=elapsed,count=len(stops))


class TracedFarm(RealStardewEnv):
    def start_trace(self):
        self.trace = []
        self.total = SMDPTransition()

    def step(self,action):
        out = super().step(action)
        state,reward,_,_,info = out
        if hasattr(self,"trace"):
            dt = info["duration_ticks"]
            self.total.add(reward,dt)
            self.trace.append(dict(action=action.action_type,params=action.params,dt=dt,
                                   reward=reward,ok=info["action_result"]["ok"],after=snapshot(state)))
        return out


class LoggedPlanner(FieldPlanner):
    def __init__(self,method,model):
        super().__init__(method,model)
        self.decisions = []

    def plan_next_task(self,state,goal,history):
        task = super().plan_next_task(state,goal,history)
        if task:
            self.decisions.append(task.params)
        return task


def play(env,group,method,model):
    s = prepare(env)
    env.start_trace()
    planner = LoggedPlanner(method,model)
    strategy = FixedGoalStrategy("plant_batch",dict(plots=group,ticks=BUDGET))
    agent = AgentRuntime(env,create_default_registry(),strategy,planner)
    history = agent.run_episode(reset_env=False)
    end = snapshot(agent.last_state)
    ticks = end["tick"]-s.tick
    if ticks!=sum(o.ticks_elapsed for o in history) or ticks!=env.total.duration_ticks:
        raise RuntimeError("Task clock drift")
    elapsed = 0
    count = 0
    errors = []
    completed = set()
    for decision,outcome in zip(planner.decisions,history,strict=True):
        elapsed += outcome.ticks_elapsed
        errors.append(outcome.ticks_elapsed-decision["estimated_ticks"])
        if outcome.succeeded:
            completed.add(decision["target"])
            count += int(elapsed<=BUDGET)
    n = len(completed)
    valid = (len(history)==n and completed.issubset(group)
             and set(end["wet"])==set(end["tilled"])==completed
             and set(end["planted"])=={(*tile,"24") for tile in completed}
             and (end["stamina"],end["seeds"],end["water"])==(270-4*n,15-n,40-n))
    return dict(initial=snapshot(s),history=[asdict(o) for o in history],decisions=planner.decisions,
                trace=env.trace,discounted=env.total.discounted_reward,reward=env.total.cumulative_reward,
                result=dict(ticks=ticks,count=count if valid else 0,errors=errors,valid=valid,
                            overrun=ticks>BUDGET,stops=[d["target"] for d in planner.decisions]))


def summarize(data):
    stats = {}
    for m in METHODS:
        rows = [r[m] for r in data]
        counts = np.array([r["count"] for r in rows])
        diff = counts-np.array([r["nearest"]["count"] for r in data])
        stats[m] = dict(mean=float(counts.mean()),histogram=np.bincount(counts,minlength=9).tolist(),
                        mean_ticks=float(np.mean([r["ticks"] for r in rows])),
                        more=int((diff>0).sum()),equal=int((diff==0).sum()),less=int((diff<0).sum()),
                        failures=sum(not r.get("valid",True) for r in rows),
                        overruns=sum(r.get("overrun",False) for r in rows))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("split",choices=("pilot","offline","live"))
    parser.add_argument("--run",required=True)
    args = parser.parse_args()
    if not args.session.isidentifier() or not args.run.isidentifier():
        parser.error("Use fresh identifiers")
    torch.set_num_threads(1)
    folder = RUNS/args.session
    folder.mkdir(parents=True)
    mid = f"{args.run}_route_11"
    _,payload = ModelHub(ROOT/"data/experiments/models").load_checkpoint(mid)
    net = RouteValue()
    net.load_state_dict(payload["model_state"])
    net.eval()
    records = []
    groups = samples(args.split)
    start = time.perf_counter()
    if args.split=="offline":
        for group in groups:
            records.append({m:simulate(FieldPlanner(m,net),group) for m in METHODS})
    else:
        with isolated(folder) as c:
            env = TracedFarm(c,scope=ObservationScope.FARMING,max_steps=50000)
            if c.send_admin(AdminCommand(command_type="prepare_farm_trial"))["stage"]!="entering":
                raise RuntimeError("Expected a new farmhouse")
            env.observe()
            env.step(AgentAction(action_type="noop",repeat_ticks=110))
            (folder/"control.json").write_text(json.dumps(controls(env)))
            for i,group in enumerate(groups):
                row = {}
                offset = i%len(METHODS)
                for m in METHODS[offset:]+METHODS[:offset]:
                    task = play(env,group,m,net)
                    (folder/f"{i:03}_{m}.json").write_text(json.dumps(task))
                    row[m] = task["result"]
                records.append(row)
                print(i,{m:r["count"] for m,r in row.items()},flush=True)
    (folder/"records.json").write_text(json.dumps(dict(groups=groups,records=records)))
    summary = dict(session=args.session,split=args.split,model=mid,budget=BUDGET,n=len(groups),
                   seconds=round(time.perf_counter()-start,3),methods=summarize(records))
    if args.split!="offline":
        errors = [abs(e) for row in records for r in row.values() for e in r["errors"]]
        summary.update(plots=len(errors),mae=float(np.mean(errors)),max_error=max(errors))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()

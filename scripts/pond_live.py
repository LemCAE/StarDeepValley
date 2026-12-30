"""K09 fixture checks and K11 matched live trials with frozen offline predictions."""
import argparse
from dataclasses import asdict
import hashlib
import json
import time

import numpy as np
import torch

from pond_study import ROOT,RUNS,draw,evaluate,load_net,summarize
from field_budget import TracedFarm,isolated,ObservationScope,AdminCommand,AgentAction,snapshot
from stardeep.agent import AgentRuntime,FixedGoalStrategy
from stardeep.agent.pond_planner import PondPlanner
from stardeep.skills import SkillRegistry
from stardeep.skills.pond import PondJob,obstacles,seed_stocks
from stardeep.sim.pond import ROCKS,RESERVE,HARVEST,POND,Board

METHODS = ("rate","two","goal_11","exact")


class PondEnv(TracedFarm):
    def step(self,action):
        result = super().step(action)
        if hasattr(self,"trace"):
            self.trace[-1]["after"]["stocks"] = seed_stocks(result[0])
        return result


def prepare(env,b):
    cmd = AdminCommand(command_type="prepare_farm_trial",params=dict(pond=True,x=b.start[0],y=b.start[1],
                       water=b.water,stamina=RESERVE+4*b.cap,rocks=b.rocks))
    if env.client.send_admin(cmd)["stage"]!="ready":
        raise RuntimeError("Fixture failed")
    s = env.observe()
    p = s.player
    if (not s.paused or p.location!="Farm" or s.time.weather!="Sun" or s.time.time_of_day!=600
            or s.farm.tilled_tiles or p.using_tool or not p.can_move or p.skills.farming!=0
            or p.current_tool_index!=0 or p.facing!=0 or p.water_left!=b.water
            or seed_stocks(s)!=(15,)*4 or p.stamina!=RESERVE+4*b.cap
            or (p.x,p.y)!=(b.start[0]*64,b.start[1]*64+16)
            or obstacles(s)!=(ROCKS if b.rocks else frozenset()) or (70,30) not in s.map.refill_tiles):
        raise RuntimeError(f"Unmatched initial state: {snapshot(s)}")
    return s


def control(env):
    dry = Board((64,30),(),(),320,3,0,True)
    pre = prepare(env,dry)
    job = PondJob()
    job.reset(dict(stance=(64,30),crop=0))
    if job.can_initiate(pre):
        raise RuntimeError("Dry planting allowed")
    post = env.step(AgentAction(action_type="move",repeat_ticks=24,params={"direction":1}))[0]
    if post.player.tile_x!=64:
        raise RuntimeError("Expected real collision")
    pre = prepare(env,Board(POND,(),(),320,3,0,True))
    job.reset(dict(stance=POND))
    state = pre
    if not job.can_initiate(state):
        raise RuntimeError("No refill")
    while not job.is_terminated(state)[0]:
        state = env.step(job.select_action(state))[0]
    if state.player.water_left!=40 or pre.player.stamina!=state.player.stamina or state.tick-pre.tick!=44:
        raise RuntimeError("Refill check failed")
    return dict(dry_rejected=True,blocked_at=post.player.x,initial=snapshot(pre),end=snapshot(state))


def verify(initial,trace,decisions,history,b,alpha):
    """Credit only on-time, independently observed crop and resource changes."""
    cursor = 0
    before = initial
    path,credited,errors = [],[],[]
    valid = True
    for action,task in zip(decisions,history,strict=True):
        j = action["job"]
        path.append(j)
        until = before["tick"]+task.ticks_elapsed
        while cursor<len(trace) and trace[cursor]["after"]["tick"]<=until:
            cursor += 1
        end = trace[cursor-1]["after"] if cursor else initial
        errors.append(task.ticks_elapsed-action["expected"])
        ok = (task.succeeded and end["tick"]==until and end["stamina"]>=RESERVE and not end["busy"])
        if j==6:
            ok &= (end["water"]==40 and before["water"]<40 and
                   all(before[k]==end[k] for k in ("stocks","stamina","planted","wet","tilled")))
        else:
            x,y = b.sites[j]
            tile = (x,y-1)
            stocks = list(before["stocks"])
            stocks[b.crops[j]] -= 1
            ok &= (tuple(stocks)==tuple(end["stocks"]) and before["water"]-end["water"]==1
                   and before["stamina"]-end["stamina"]==4
                   and set(map(tuple,end["wet"]))==set(map(tuple,before["wet"]))|{tile}
                   and set(map(tuple,end["tilled"]))==set(map(tuple,before["tilled"]))|{tile}
                   and set(map(tuple,end["planted"]))==set(map(tuple,before["planted"]))|{(*tile,HARVEST[b.crops[j]])})
            if ok and until-initial["tick"]<=b.ticks:
                credited.append(j)
        valid &= ok
        before = end
    if cursor!=len(trace) or len(set(path))!=len(path):
        raise RuntimeError("Invalid trace")
    p = b.problem(alpha)
    ticks = before["tick"]-initial["tick"]
    return dict(path=path,count=len(credited),ticks=ticks,utility=float(p.prizes[credited].sum()),
                profit=int(p.margins[credited].sum()),valid=bool(valid),overrun=ticks>b.ticks,
                errors=errors,refill=6 in path,proactive=6 in path and path.index(6)<b.water)


def play(env,b,alpha,key,model):
    state = prepare(env,b)
    env.start_trace()
    planner = PondPlanner("learned" if key=="goal_11" else key,model)
    skills = SkillRegistry()
    skills.register(PondJob())
    agent = AgentRuntime(env,skills,FixedGoalStrategy("pond_orders",dict(board=b,alpha=alpha)),planner)
    history = agent.run_episode(reset_env=False)
    initial = dict(**snapshot(state),stocks=seed_stocks(state))
    result = verify(initial,env.trace,planner.decisions,history,b,alpha)
    if result["ticks"]!=env.total.duration_ticks:
        raise RuntimeError("Clock drift")
    return dict(initial=initial,trace=env.trace,decisions=planner.decisions,history=[asdict(t) for t in history],
                reward=env.total.cumulative_reward,discounted=env.total.discounted_reward,result=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--run",required=True)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    if not args.run.isidentifier() or not args.session.isidentifier():
        parser.error("Use fresh identifiers")
    torch.set_num_threads(1)
    model,_ = load_net(args.run,"goal_11")
    directory = RUNS/args.run
    boards = draw()["pilot" if args.pilot else "live"]
    if args.pilot:
        rows = evaluate(boards,(0.,1.),{"goal_11":model})
        sha = None
    else:
        raw = (directory/"live.json").read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        saved = json.loads(raw)
        if (sha!=json.loads((directory/"summary.json").read_text())["forecast_sha256"]
                or saved["boards"]!=json.loads(json.dumps([asdict(b) for b in boards]))):
            raise ValueError("Frozen forecast mismatch")
        rows = saved["rows"]
    folder = RUNS/args.session
    folder.mkdir(parents=True)
    observed = []
    with isolated(folder) as c:
        env = PondEnv(c,scope=ObservationScope.FARMING,max_steps=50000)
        if c.send_admin(AdminCommand(command_type="prepare_farm_trial"))["stage"]!="entering":
            raise RuntimeError("Expected new farmhouse")
        env.observe()
        env.step(AgentAction(action_type="noop",repeat_ticks=110))
        check = control(env)
        (folder/"controls.json").write_text(json.dumps(check))
        start = time.perf_counter()
        for r in rows:
            i,a = r["board"],r["alpha"]
            order = i%4
            measured = {}
            for key in METHODS[order:]+METHODS[:order]:
                trial = play(env,boards[i],a,key,model)
                (folder/f"{i:03}_{int(a)}_{key}.json").write_text(json.dumps(trial))
                v = trial["result"]
                pred = r["results"][key]
                v.update(gap=r["results"]["exact"]["utility"]-v["utility"],
                         matched=all(v[k]==pred[k] for k in ("path","ticks","utility","count")))
                measured[key] = v
            observed.append(dict(board=i,alpha=a,results=measured))
            print(i,a,{k:v["utility"] if v["matched"] and v["valid"] else v for k,v in measured.items()},flush=True)
        seconds = time.perf_counter()-start
    (folder/"pairs.json").write_text(json.dumps(observed))
    all_runs = [v for r in observed for v in r["results"].values()]
    summary = dict(session=args.session,run=args.run,pilot=args.pilot,forecast_sha256=sha,seconds=seconds,
                   dll_sha256=hashlib.sha256((folder/"mods/StarDeepBridge/StarDeepBridge.dll").read_bytes()).hexdigest(),
                   trials=len(all_runs),failures=sum(not r["valid"] for r in all_runs),
                   overruns=sum(r["overrun"] for r in all_runs),mismatched=sum(not r["matched"] for r in all_runs),
                   timing_errors=sum(e!=0 for r in all_runs for e in r["errors"]),
                   completed=sum(r["count"] for r in all_runs),results=summarize(observed),
                   by_goal={str(a):summarize([r for r in observed if r["alpha"]==a]) for a in (0.,1.)})
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()

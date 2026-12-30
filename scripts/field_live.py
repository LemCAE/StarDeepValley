"""K04 and K06. Fresh lab, legal actions, paired routes and per-step receipts."""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

from field_route import ROOT, RUNS, METHODS, START, ModelHub, RouteValue, layouts, routes
from phase1_live import isolated, AgentAction, AdminCommand, ObservationScope, RealStardewEnv
from stardeep.skills.farming import ParsnipPlot, seed_count, plot_phase
from stardeep.env.base import SMDPTransition

LIMIT = 660


def snapshot(s):
    p = s.player
    return dict(tick=s.tick,clock=s.time.time_of_day,x=p.x,y=p.y,face=p.facing,
                stamina=p.stamina,seeds=seed_count(s),water=p.water_left,slot=p.current_tool_index,
                busy=p.using_tool or not p.can_move,tilled=sorted(s.farm.tilled_tiles),
                planted=sorted((c.tile_x,c.tile_y,c.crop_id) for c in s.farm.crops),
                wet=sorted(s.farm.watered_tiles))


def prepare(env):
    if env.client.send_admin(AdminCommand(command_type="prepare_farm_trial"))["stage"]!="ready":
        raise RuntimeError("Not on farm")
    s = env.observe()
    v = snapshot(s)
    if (not s.paused or s.player.location!="Farm" or s.time.weather!="Sun"
            or s.player.skills.farming!=0 or v["busy"] or s.menu.active_menu or s.event.in_event
            or (v["x"],v["y"],v["face"],v["clock"],v["stamina"],v["water"],v["seeds"],v["slot"])
            != (3712,1424,0,600,270,40,15,0) or v["tilled"] or v["planted"] or v["wet"]):
        raise RuntimeError(f"Unmatched start: {v}")
    return s


def run_route(env, initial, targets, interrupt=False):
    state = initial
    trace,plots = [],[]
    status = "success"
    resumed = []
    task = SMDPTransition()
    for tile in targets:
        skill = ParsnipPlot(tile)
        if not skill.can_initiate(state):
            status = "cannot_initiate"
            break
        before = snapshot(state)
        part = SMDPTransition()
        attempts = 0
        moves = 0
        while True:
            done,ok,reason = skill.is_terminated(state)
            if done:
                break
            phase = plot_phase(state,tile)
            if interrupt and phase in ("plant","water") and phase not in resumed and not state.player.using_tool:
                # Lose all option memory and restart from the actual observed plot.
                resumed.append(phase)
                skill = ParsnipPlot(tile)
                if not skill.can_initiate(state):
                    raise RuntimeError("Failed restart")
            action = skill.select_action(state)
            attempts += int(action.action_type in ("use_tool","plant_seed"))
            previous = state.tick
            state,reward,_,truncated,info = env.step(action)
            dt = state.tick-previous
            if dt!=action.repeat_ticks or not state.paused or truncated:
                raise RuntimeError("Uncontrolled transition")
            part.add(reward,dt)
            task.add(reward,dt)
            moves += dt if action.action_type=="move" else 0
            trace.append(dict(target=tile,phase=phase,action=action.action_type,params=action.params,
                              dt=dt,reward=reward,ok=info["action_result"]["ok"],
                              error=info["action_result"]["error_code"],after=snapshot(state)))
        after = snapshot(state)
        if not ok:
            status = reason
        elif ((before["seeds"]-after["seeds"],before["water"]-after["water"],
               before["stamina"]-after["stamina"])!=(1,1,4)
              or set(after["tilled"])!=set(before["tilled"])|{tile}
              or set(after["wet"])!=set(before["wet"])|{tile}
              or set(after["planted"])!=set(before["planted"])|{(*tile,"24")}):
            status = "unexpected_effect"
        plots.append(dict(tile=tile,ticks=part.duration_ticks,walk=moves,attempts=attempts,
                          reward=part.cumulative_reward,discounted=part.discounted_reward,
                          reason=status,elapsed=state.tick-initial.tick))
        if status!="success":
            break
    end = snapshot(state)
    return dict(status=status,initial=snapshot(initial),targets=targets,ticks=task.duration_ticks,
                walk=sum(p["walk"] for p in plots),clock_minutes=(end["clock"]//100-6)*60+end["clock"]%100,
                stamina=initial.player.stamina-state.player.stamina,reward=task.cumulative_reward,
                discounted=task.discounted_reward,plots=plots,trace=trace,resumed=resumed)


def controls(env):
    first = prepare(env)
    env.step(AgentAction(action_type="select_slot",params={"slot":6}))
    s,_,_,_,info = env.step(AgentAction(action_type="plant_seed"))
    bare = info["action_result"]
    if (bare["ok"] or bare["error_code"]!="PLACEMENT_FAILED" or seed_count(s)!=seed_count(first)
            or s.farm.crops or s.farm.tilled_tiles or s.player.stamina!=first.player.stamina):
        raise RuntimeError(f"Expected rejected bare-soil placement: {bare} {snapshot(s)}")
    resumed = run_route(env,prepare(env),[START],True)
    if resumed["status"]!="success" or resumed["resumed"]!=["plant","water"] or resumed["plots"][0]["attempts"]!=3:
        raise RuntimeError("Failed interruption check")
    return dict(bare=bare,after_bare=snapshot(s),restart=resumed)


def plans(run, pilot):
    split = "pilot" if pilot else "live"
    path = RUNS/run/f"{split}.npz"
    records = dict(np.load(path))
    xy = layouts(split)
    np.testing.assert_array_equal(records["layouts"],xy)
    model = RouteValue()
    mid = f"{run}_route_11"
    hub = ModelHub(ROOT/"data/experiments/models")
    _,payload = hub.load_checkpoint(mid)
    model.load_state_dict(payload["model_state"])
    for m in METHODS:
        key = "graph_11" if m=="graph" else m
        order,d = routes(xy,START,m,model.eval())
        np.testing.assert_array_equal(order,records[key])
        np.testing.assert_array_equal(d,records[key+"_length"])
    return records,dict(run=run,model=mid,pilot=pilot,
                        routes_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        model_sha256=hashlib.sha256((hub.model_dir(mid)/"weights.pt").read_bytes()).hexdigest())


def summarize(records):
    stats = {}
    nearest = {r["layout"]:r["ticks"] for r in records if r["method"]=="nearest" and r["status"]=="success"}
    for method in METHODS:
        trials = [r for r in records if r["method"]==method]
        success = [r for r in trials if r["status"]=="success"]
        diffs = np.array([r["ticks"]-nearest[r["layout"]] for r in success if r["layout"] in nearest])
        pair = {}
        if len(diffs):
            pair = dict(delta=float(diffs.mean()),faster=int((diffs<0).sum()),equal=int((diffs==0).sum()),
                        slower=int((diffs>0).sum()))
        stats[method] = dict(trials=len(trials),successes=len(success),
            on_time=sum(r["ticks"]<=LIMIT for r in success),
            retries=sum(max(0,p["attempts"]-3) for r in trials for p in r["plots"]),
            rejected=sum(not a["ok"] for r in trials for a in r["trace"]),
            means={k:float(np.mean([r[k] for r in success])) for k in
                   ("distance","ticks","walk","clock_minutes","stamina")} if success else {},
            quantiles=np.percentile([r["ticks"] for r in success],[10,50,90]).tolist() if success else [],
            vs_nearest=pair)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--run",required=True)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    if not args.session.isidentifier() or not args.run.isidentifier():
        parser.error("Expected identifiers")
    torch.set_num_threads(1)
    archive,manifest = plans(args.run,args.pilot)
    folder = RUNS/args.session
    folder.mkdir(parents=True)
    manifest.update(session=args.session,limit=LIMIT,
                    dll_sha256=hashlib.sha256((ROOT/"mods/StarDeepBridge/bin/Release/StarDeepBridge.dll").read_bytes()).hexdigest())
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2))
    records = []
    with isolated(folder) as c:
        env = RealStardewEnv(c,scope=ObservationScope.FARMING,max_steps=50000)
        if c.send_admin(AdminCommand(command_type="prepare_farm_trial"))["stage"]!="entering":
            raise RuntimeError("Expected a new farmhouse")
        env.observe()
        env.step(AgentAction(action_type="noop",repeat_ticks=110))
        check = controls(env)
        (folder/"control.json").write_text(json.dumps(check,indent=2))
        start = time.perf_counter()
        for i,points in enumerate(archive["layouts"]):
            offset = i%len(METHODS)
            times = {}
            for method in METHODS[offset:]+METHODS[:offset]:
                key = "graph_11" if method=="graph" else method
                targets = list(map(tuple,points[archive[key][i]].tolist()))
                result = run_route(env,prepare(env),targets)
                result.update(layout=i,method=method,distance=int(archive[key+"_length"][i]))
                (folder/f"{i:03}_{method}.json").write_text(json.dumps(result))
                records.append(result)
                times[method] = result["ticks"] if result["status"]=="success" else result["status"]
            print(i,times,flush=True)
        seconds = time.perf_counter()-start
    summary = dict(manifest=manifest,seconds=round(seconds,3),methods=summarize(records),
                   negative=check["bare"]["error_code"],restart=check["restart"]["resumed"],
                   paired=[{k:r[k] for k in ("layout","method","status","distance","ticks","walk","clock_minutes")}
                           for r in records])
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary["methods"])


if __name__=="__main__":
    main()

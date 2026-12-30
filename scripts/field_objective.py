"""K08. Change the teacher's horizon while holding architecture and examples fixed."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch

from field_route import ROOT, RUNS, SEEDS, START, ModelHub, ModelMetadata, RouteValue, remaining_costs, routes
from field_budget import (BUDGET, samples, FieldPlanner, simulate, TracedFarm, isolated,
                          ObservationScope, AdminCommand, AgentAction, controls, play)
from stardeep.agent.field_planner import travel_cost

OBJECTIVES = ("full","omit2")
METHODS = ("nearest","full","omit2","exhaustive")
STREAMS = dict(train=(140011,2048),validation=(140012,256),test=(140013,1024),
               live=(140014,32),pilot=(140015,2))


def groups(split):
    grid = [(x,y) for x in range(55,62) for y in range(20,25)]
    used = {group for name in ("pilot","offline","live") for group in samples(name)}
    from field_route import layouts
    used.update(tuple(map(tuple,g.tolist())) for g in layouts("eight"))
    for name,(seed,size) in STREAMS.items():
        rng = np.random.default_rng(seed)
        batch = []
        while len(batch)<size:
            group = tuple(sorted(grid[j] for j in rng.choice(len(grid),8,replace=False)))
            if group not in used:
                used.add(group)
                batch.append(group)
        if name==split:
            return np.array(batch)
    raise ValueError(split)


def omit_two(xy):
    """Each column fixes the first stop. Minimize over subsets containing that stop."""
    n = xy.shape[1]
    best = np.full(xy.shape[:2],np.inf)
    for ids in combinations(range(n),n-2):
        best[:,ids] = np.minimum(best[:,ids],remaining_costs(xy[:,ids]))
    return best


def labels(points):
    rng = np.random.default_rng(140111)
    shuffled = rng.permuted(np.tile(np.arange(8),(len(points),1)),axis=1)
    xy = points[np.arange(len(points))[:,None],shuffled]
    result = {}
    for k in range(3,9):
        part = xy[:,:k]
        result[k] = dict(x=torch.tensor(part,dtype=torch.float32))
        for key,func in zip(OBJECTIVES,(remaining_costs,omit_two)):
            y = func(part)
            result[k][key] = torch.tensor(y-y.mean(1,keepdims=True),dtype=torch.float32)
    return result


def predictions(points,method,model=None):
    """Vectorized route prefixes. Stop before the first option that exceeds the budget."""
    # Match the online planner's lexicographic tie break even for unsorted inputs.
    batch = np.arange(len(points))[:,None]
    canonical = np.lexsort((points[:,:,1],points[:,:,0]),axis=1)
    ranked,_ = routes(points[batch,canonical],START,method,model)
    order = canonical[batch,ranked]
    stops = points[batch,order]
    start = np.broadcast_to(START,(len(points),1,2))
    ticks = travel_cost(np.concatenate([start,stops[:,:-1]],axis=1),stops).cumsum(1)
    counts = (ticks<=BUDGET).sum(1)
    return order,counts,ticks[np.arange(len(points)),counts-1]


def fit(seed,objective,data,val,epochs):
    torch.manual_seed(seed)
    net = RouteValue()
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    history = []
    start = time.perf_counter()
    n = len(data[8]["x"])
    for epoch in range(1,epochs+1):
        total = 0.
        for ids in torch.randperm(n).split(128):
            for row in data.values():
                loss = (net(row["x"][ids])-row[objective][ids]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()*len(ids)
        if epoch==1 or epoch%4==0 or epoch==epochs:
            counts = predictions(val,"graph",net)[1]
            history.append(dict(epoch=epoch,mse=total/(6*n),six=float((counts>=6).mean())))
    return net,dict(history=history,seconds=round(time.perf_counter()-start,3))


def stats(counts):
    result = {}
    ref = counts["nearest"]
    for key,c in counts.items():
        result[key] = dict(mean=float(c.mean()),six=int((c>=6).sum()),rate=float((c>=6).mean()),
                           more=int((c>ref).sum()),less=int((c<ref).sum()))
    return result


def offline(points,nets,dest):
    records = {"layouts":points}
    counts = {}
    for key,net in {"nearest":None,**nets}.items():
        method = "nearest" if net is None else "graph"
        order,c,t = predictions(points,method,net)
        records[key+"_order"] = order
        records[key+"_ticks"] = t
        counts[key] = c
    planner = FieldPlanner("exhaustive")
    reference = [simulate(planner,list(map(tuple,g.tolist()))) for g in points]
    counts["exhaustive"] = np.array([r["count"] for r in reference])
    records["exhaustive_ticks"] = np.array([r["ticks"] for r in reference])
    if any((c>counts["exhaustive"]).any() for c in counts.values()):
        raise ValueError("Reference violated")
    np.savez_compressed(dest,**records,**counts)
    return stats(counts)


def deploy(session,nets,file):
    archive = dict(np.load(file))
    folder = RUNS/session
    folder.mkdir(parents=True)
    counts = {m:[] for m in METHODS}
    details = []
    with isolated(folder) as c:
        env = TracedFarm(c,scope=ObservationScope.FARMING,max_steps=50000)
        if c.send_admin(AdminCommand(command_type="prepare_farm_trial"))["stage"]!="entering":
            raise RuntimeError("Expected new lab")
        env.observe()
        env.step(AgentAction(action_type="noop",repeat_ticks=110))
        (folder/"control.json").write_text(json.dumps(controls(env)))
        for i,xy in enumerate(archive["layouts"]):
            group = list(map(tuple,xy.tolist()))
            offset = i%len(METHODS)
            for key in METHODS[offset:]+METHODS[:offset]:
                name = key+"_11" if key in OBJECTIVES else key
                method = "graph" if key in OBJECTIVES else key
                trial = play(env,group,method,nets.get(name))
                (folder/f"{i:03}_{key}.json").write_text(json.dumps(trial))
                row = trial["result"]
                counts[key].append(row["count"])
                details.append(dict(layout=i,method=key,count=row["count"],ticks=row["ticks"],
                                    expected_count=int(archive[name][i]),
                                    expected_ticks=int(archive[name+"_ticks"][i]),
                                    valid=row["valid"],overrun=row["overrun"],
                                    errors=row["errors"]))
            print(i,[counts[m][-1] for m in METHODS],flush=True)
    summary = dict(session=session,forecast_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                   results=stats({m:np.array(x) for m,x in counts.items()}),
                   failed=sum(not r["valid"] for r in details),overrun=sum(r["overrun"] for r in details),
                   count_errors=sum(r["count"]!=r["expected_count"] for r in details),
                   time_errors=sum(r["ticks"]!=r["expected_ticks"] for r in details))
    (folder/"pairs.json").write_text(json.dumps(details))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("stage",choices=("pilot","train","test","live"))
    parser.add_argument("--session")
    args = parser.parse_args()
    if not args.run.isidentifier() or (args.stage=="live" and not (args.session and args.session.isidentifier())):
        parser.error("Use fresh identifiers, live requires --session")
    torch.set_num_threads(1)
    folder = RUNS/args.run
    folder.mkdir(parents=True,exist_ok=True)
    hub = ModelHub(ROOT/"data/experiments/models")
    pilot = args.stage=="pilot"
    path = folder/"manifest.json"
    files = [Path(__file__),ROOT/"src/stardeep/ml/field_route.py",ROOT/"src/stardeep/agent/field_planner.py",
             ROOT/"scripts/field_route.py",ROOT/"scripts/field_budget.py",ROOT/"scripts/field_live.py",
             ROOT/"src/stardeep/skills/farming.py"]
    manifest = dict(pilot=pilot,splits={k:list(v) for k,v in STREAMS.items()},budget=BUDGET,
                    numpy=np.__version__,torch=str(torch.__version__),
                    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    if path.exists() and json.loads(path.read_text())!=manifest:
        parser.error("Run mismatch")
    if args.stage in ("test","live") and not path.exists():
        parser.error("Train first")
    path.write_text(json.dumps(manifest,indent=2))
    if args.stage in ("pilot","train"):
        points = groups("train")[:128 if pilot else 2048]
        val = groups("validation")[:64 if pilot else 256]
        data = labels(points)
        np.savez_compressed(folder/"development.npz",train=points,validation=val)
    training,nets = {},{}
    for seed in SEEDS[:1] if pilot else SEEDS:
        for objective in OBJECTIVES:
            key = f"{objective}_{seed}"
            mid = f"{args.run}_{key}"
            if args.stage in ("pilot","train") and not (hub.model_dir(mid)/"metadata.json").exists():
                epochs = 2 if pilot else 16
                net,metrics = fit(seed,objective,data,val,epochs)
                meta = ModelMetadata(mid,"plot_route",str(net),seed=seed,obs_dim=2,action_dim=1,
                    config=dict(samples=len(points),batch=128,lr=.003,epochs=epochs,objective=objective),
                    train_steps=epochs*len(data)*len(points)//128,metrics=metrics)
                hub.save_checkpoint(meta,net.state_dict())
            meta,ckpt = hub.load_checkpoint(mid)
            net = RouteValue()
            net.load_state_dict(ckpt["model_state"])
            nets[key] = net.eval()
            training[key] = meta.metrics
            print(key,meta.metrics["history"][-1],flush=True)
    if args.stage=="live":
        file = folder/"live.npz"
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        if sha!=json.loads((folder/"summary.json").read_text())["forecast_sha256"]:
            raise ValueError("Live predictions have changed")
        deploy(args.session,nets,file)
    elif args.stage!="train":
        test = "pilot" if pilot else "test"
        stats_test = offline(groups(test),nets,folder/f"{test}.npz")
        summary = dict(run=args.run,manifest=manifest,training=training,results=stats_test)
        if not pilot:
            file = folder/"live.npz"
            offline(groups("live"),nets,file)
            summary["forecast_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(stats_test)


if __name__=="__main__":
    main()

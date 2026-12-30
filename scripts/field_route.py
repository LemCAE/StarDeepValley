"""K05. Train a route value network and freeze paths for a separate K06 lab."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from stardeep.ml import ModelHub, ModelMetadata
from stardeep.ml.field_route import remaining_costs, RouteValue, routes

RUNS = ROOT/"data/experiments/runs"
START = (58,21)  # target coordinates; the player's standing tile is one row south
METHODS = ("row","snake","nearest","graph","exact")
SEEDS = (11,23,47)
SPLITS = dict(train=(140001,4096,6),validation=(140002,512,6),six=(140003,2048,6),
              eight=(140004,1024,8),live=(140005,32,6),pilot=(140006,3,6))


def layouts(split):
    """Independent random streams, rejecting exact duplicates in earlier splits."""
    used = set()
    grid = [(x,y) for x in range(55,62) for y in range(20,25)]
    probe = grid.copy()
    np.random.default_rng(140000).shuffle(probe)
    used.update(tuple(sorted(probe[i:i+6])) for i in range(0,len(probe),6))
    for name,(seed,n,k) in SPLITS.items():
        rng = np.random.default_rng(seed)
        group = []
        while len(group)<n:
            points = tuple(sorted(grid[i] for i in rng.choice(len(grid),k,replace=False)))
            if points not in used:
                used.add(points)
                group.append(points)
        if name==split:
            return np.asarray(group)
    raise ValueError(split)


def labels(points):
    rng = np.random.default_rng(140101)
    shuffled = rng.permuted(np.arange(len(points)*6).reshape(-1,6)%6,axis=1)
    xy = points[np.arange(len(points))[:,None],shuffled]
    result = {}
    for k in range(3,7):
        part = xy[:,:k]
        y = remaining_costs(part)
        result[k] = (torch.tensor(part,dtype=torch.float32),
                     torch.tensor(y-y.mean(1,keepdims=True),dtype=torch.float32))
    return result


def fit(seed, inputs, val, epochs):
    torch.manual_seed(seed)
    net = RouteValue()
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    best = routes(val,START,"exact")[1]
    history = []
    start = time.perf_counter()
    n = len(inputs[6][0])
    for epoch in range(1,epochs+1):
        total = 0.
        for ids in torch.randperm(n).split(128):
            for k in (3,4,5,6):
                x,y = inputs[k]
                loss = (net(x[ids])-y[ids]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()*len(ids)
        if epoch==1 or epoch%4==0 or epoch==epochs:
            gap = routes(val,START,"graph",net)[1]-best
            history.append(dict(epoch=epoch,mse=total/(4*n),val_excess=float(gap.mean())))
    return net,dict(history=history,seconds=round(time.perf_counter()-start,3),
                    parameters=sum(p.numel() for p in net.parameters()))


def evaluate(points, models, file):
    records = {"layouts":points}
    results = {}
    for name,net in models.items():
        order,d = routes(points,START,"graph" if net is not None else name,net)
        records[name] = order
        records[name+"_length"] = d
    for name in models:
        d = records[name+"_length"]
        gap = d-records["exact_length"]
        if gap.min()<0:
            raise ValueError("Path shorter than reference")
        results[name] = dict(mean=float(d.mean()),excess=float(gap.mean()),
                             optimal=float((gap==0).mean()),excess_p90=float(np.percentile(gap,90)))
    np.savez_compressed(file,**records)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("stage",choices=("pilot","train","test"))
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Expected run identifier")
    torch.set_num_threads(1)
    pilot = args.stage=="pilot"
    folder = RUNS/args.run
    folder.mkdir(exist_ok=True,parents=True)
    files = [Path(__file__),ROOT/"src/stardeep/ml/field_route.py"]
    manifest = dict(pilot=pilot,splits={k:list(v) for k,v in SPLITS.items()},
                    numpy=np.__version__,torch=str(torch.__version__),
                    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    path = folder/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=manifest:
        parser.error("Run or source mismatch")
    if args.stage=="test" and not path.exists():
        parser.error("Train first")
    path.write_text(json.dumps(manifest,indent=2))
    hub = ModelHub(ROOT/"data/experiments/models")
    models = {k:None for k in METHODS if k!="graph"}
    training = {}
    if args.stage!="test":
        points = layouts("train")[:128 if pilot else 4096]
        val = layouts("validation")[:64 if pilot else 512]
        inputs = labels(points)
        np.savez_compressed(folder/"development.npz",train=points,validation=val)
    for seed in SEEDS[:1] if pilot else SEEDS:
        mid = f"{args.run}_route_{seed}"
        if args.stage!="test" and not (hub.model_dir(mid)/"metadata.json").exists():
            epochs = 2 if pilot else 24
            net,metrics = fit(seed,inputs,val,epochs)
            meta = ModelMetadata(mid,"plot_route",str(net),seed=seed,obs_dim=2,action_dim=1,
                                 config=dict(samples=len(points),batch=128,lr=.003,epochs=epochs,
                                             target="centered remaining distance",sizes=[3,4,5,6]),
                                 train_steps=epochs*4*len(points)//128,metrics=metrics)
            hub.save_checkpoint(meta,net.state_dict())
        meta,checkpoint = hub.load_checkpoint(mid)
        net = RouteValue()
        net.load_state_dict(checkpoint["model_state"])
        models[f"graph_{seed}"] = net.eval()
        training[mid] = meta.metrics
        print(mid,meta.metrics,flush=True)
    if not pilot and args.stage!="test":
        return
    results = {}
    for split in (["pilot"] if pilot else ["six","eight","live"]):
        stats = evaluate(layouts(split),models,folder/f"{split}.npz")
        if split!="live":
            results[split] = stats
            print(split,stats)
    summary = dict(run=args.run,manifest=manifest,training=training,results=results)
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()

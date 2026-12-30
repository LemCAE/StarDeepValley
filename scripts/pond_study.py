"""K10. Budgeted planting, with common layouts across coverage and economic goals."""
import argparse
from dataclasses import asdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from stardeep.knowledge.crops import CATALOG, PRICES
from stardeep.ml import ModelHub,ModelMetadata
from stardeep.ml.pond import PondPolicy,features,teacher,choose
from stardeep.sim.pond import Board,CELLS,State

RUNS = ROOT/"data/experiments/runs"
SPLITS = dict(train=(150001,2304),validation=(150002,384),test=(150003,768),
              live=(150004,24),pilot=(150005,4))
SEEDS = (11,23,47)
GOALS = (0.,.5,1.)
BASE = ("rate","two","exact")


def draw():
    used = set()
    result = {}
    for split,(seed,n) in SPLITS.items():
        rng = np.random.default_rng(seed)
        conditions = list(itertools.product((320,480,640),(3,4,6),(1,2,40),(False,True)))
        rows = []
        for i in range(n):
            if i%len(conditions)==0:
                rng.shuffle(conditions)
            while True:
                sites = tuple(sorted(CELLS[j] for j in rng.choice(len(CELLS),6,replace=False)))
                if sites not in used:
                    used.add(sites)
                    break
            ticks,cap,water,rocks = conditions[i%len(conditions)]
            crops = tuple(map(int,rng.permutation([0,1,2,3,*rng.integers(0,4,2)])))
            rows.append(Board(CELLS[int(rng.integers(len(CELLS)))],sites,crops,ticks,cap,water,rocks))
        result[split] = rows
    return result


def dataset(boards,seed):
    rng = np.random.default_rng(seed)
    rows = []
    for b in boards:
        for alpha in GOALS:
            p,s = b.problem(alpha),State.start(b)
            while legal:=s.legal(p):
                values = teacher(p,s)
                # Decode the lexicographic key. A small time term favours faster ties.
                utility = np.ceil(values[legal]*2/10000)/2
                elapsed = utility*10000-values[legal]
                logits = (utility-.01*elapsed)/3
                mass = np.exp(logits-logits.max())
                target = np.zeros(7,np.float32)
                target[legal] = mass/mass.sum()
                rows.append((*features(p,s),target))
                j = int(rng.choice(legal)) if rng.random()<.2 else int(values.argmax())
                s = s.take(p,j)
    return tuple(torch.from_numpy(np.stack(a)) for a in zip(*rows))


def fit(seed,blind,data,val,epochs,device):
    torch.manual_seed(seed)
    net = PondPolicy(blind).to(device)
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    loss_fn = torch.nn.CrossEntropyLoss()
    history = []
    start = time.perf_counter()
    n = len(data[0])
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1,epochs+1):
        total = torch.zeros((),device=device)
        for idx in torch.randperm(n,generator=rng).split(512):
            idx = idx.to(device)
            x,edges,y = (a[idx] for a in data)
            loss = loss_fn(net(x,edges),y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach()*len(idx)
        if epoch==1 or epoch%6==0:
            with torch.no_grad():
                v = loss_fn(net(*val[:2]),val[2])
            history.append(dict(epoch=epoch,train_ce=float(total/n),val_ce=float(v)))
    if device=="cuda":
        torch.cuda.synchronize()
    return net.cpu(),dict(history=history,seconds=round(time.perf_counter()-start,3),
                          parameters=sum(p.numel() for p in net.parameters()))


def load_net(run,key):
    meta,ckpt = ModelHub(ROOT/"data/experiments/models").load_checkpoint(f"{run}_{key}")
    net = PondPolicy(meta.config["blind"])
    net.load_state_dict(ckpt["model_state"])
    return net.eval(),meta.metrics


def rollout(b,alpha,method,net=None):
    p,s = b.problem(alpha),State.start(b)
    path = []
    while (j:=choose(p,s,method,net)) is not None:
        path.append(j)
        s = s.take(p,j)
    return dict(path=path,utility=float(p.prizes[path].sum()),profit=int(p.margins[path].sum()),
                ticks=b.ticks-s.ticks,count=b.cap-s.cap,refill=6 in path,
                proactive=6 in path and path.index(6)<b.water)


def evaluate(boards,goals,nets):
    rows = []
    for i,b in enumerate(boards):
        for a in goals:
            res = {m:rollout(b,a,m) for m in BASE}
            res.update({k:rollout(b,a,"learned",net) for k,net in nets.items()})
            for stats in res.values():
                stats["gap"] = res["exact"]["utility"]-stats["utility"]
                if stats["gap"]<0:
                    raise ValueError("Reference violated")
            rows.append(dict(board=i,alpha=a,results=res))
    return rows


def summarize(rows):
    stats = {}
    for key in rows[0]["results"]:
        runs = [row["results"][key] for row in rows]
        gap = np.array([r["gap"] for r in runs])
        values = {k:round(float(np.mean([r[k] for r in runs])),6)
                  for k in ("utility","profit","count","ticks","refill","proactive","gap")}
        stats[key] = dict(**values,optimal=float((gap==0).mean()),gap_p90=float(np.percentile(gap,90)))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("stage",choices=("pilot","train","test"))
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Expected run identifier")
    torch.set_num_threads(2)
    pilot = args.stage=="pilot"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = RUNS/args.run
    folder.mkdir(parents=True,exist_ok=True)
    hub = ModelHub(ROOT/"data/experiments/models")
    boards = draw()
    files = [Path(__file__),ROOT/"src/stardeep/ml/pond.py",ROOT/"src/stardeep/sim/pond.py",
             ROOT/"src/stardeep/knowledge/crops.py",CATALOG,PRICES]
    manifest = dict(pilot=pilot,torch=str(torch.__version__),numpy=np.__version__,device=device,
                    splits={k:list(v) for k,v in SPLITS.items()},
                    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    path = folder/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=manifest:
        parser.error("Source or run mismatch")
    if not path.exists() and args.stage=="test":
        parser.error("Train first")
    path.write_text(json.dumps(manifest,indent=2))
    if args.stage!="test":
        data = dataset(boards["train"][:64 if pilot else 2304],150101)
        val = dataset(boards["validation"][:24 if pilot else 384],150102)
        np.savez_compressed(folder/"demonstrations.npz",nodes=data[0],edges=data[1],target=data[2])
        data,val = [tuple(t.to(device) for t in group) for group in (data,val)]
        print("samples",len(data[0]),len(val[0]),device,flush=True)
    observations,nets = {},{}
    for seed in SEEDS[:1] if pilot else SEEDS:
        for blind in (True,False):
            key = ("blind" if blind else "goal")+f"_{seed}"
            mid = f"{args.run}_{key}"
            if args.stage!="test" and not (hub.model_dir(mid)/"metadata.json").exists():
                epochs = 2 if pilot else 24
                net,stats = fit(seed,blind,data,val,epochs,device)
                meta = ModelMetadata(mid,"pond_job",str(net),seed=seed,obs_dim=10,action_dim=7,
                    config=dict(blind=blind,n=len(data[0]),lr=.003,batch=512,epochs=epochs),
                    train_steps=epochs*((len(data[0])+511)//512),metrics=stats)
                hub.save_checkpoint(meta,net.state_dict())
            nets[key],observations[key] = load_net(args.run,key)
            print(key,observations[key],flush=True)
    if device=="cuda" and args.stage!="test":
        print("peak allocated MiB",round(torch.cuda.max_memory_allocated()/2**20,2))
    if args.stage=="train":
        return
    split = "pilot" if pilot else "test"
    rows = evaluate(boards[split],GOALS,nets)
    def save(name,records):
        obj = dict(boards=[asdict(b) for b in boards[name]],rows=records)
        (folder/f"{name}.json").write_text(json.dumps(obj,separators=(",",":")))
    save(split,rows)
    report = dict(run=args.run,manifest=manifest,training=observations,results=summarize(rows),
                  by_goal={str(a):summarize([r for r in rows if r["alpha"]==a]) for a in GOALS})
    if not pilot:
        live = evaluate(boards["live"],(0.,1.),{"goal_11":nets["goal_11"]})
        save("live",live)
        report["forecast_sha256"] = hashlib.sha256((folder/"live.json").read_bytes()).hexdigest()
    (folder/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["results"])


if __name__=="__main__":
    main()

"""K01–K02. Learn a permutation-equivariant scoring rule over seed offers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from stardeep.knowledge.crops import CATALOG, PRICES, regular_offers, regular_shop_day
from stardeep.ml import ModelHub, ModelMetadata
from stardeep.ml.crop_choice import CropEncoder, MODES, Situation, scorer
from stardeep.sim.crop_plan import execute_batch

RUNS = ROOT/"data/experiments/runs"
SEASONS = ("spring", "summer", "fall")
NEW = {"spring":("473","474"), "summer":("481","484"), "fall":("490","493")}
VAL_DAYS = (7,14,20,25)
TEST_DAYS = (2,5,9,12,15,19,23,26)
SOURCE = regular_offers()
KNOWN = {s: sorted(set(SOURCE[s])-set(NEW[s])) for s in SEASONS}
ENC = CropEncoder(set().union(*KNOWN.values()))
SEEDS = (11,23,47)
BUDGETS = (384,4096)
SPLITS = {"train":120001,"validation":120002,"date":120003,"crop":120004,
          "joint":120005,"shelf":120006}


def situations(split, n):
    rng = np.random.default_rng(SPLITS[split])
    result = []
    unique = set()
    for i in range(n):
        season = SEASONS[i%3]
        days = [d for d in range(1,29) if regular_shop_day(season,d)]
        if split == "validation":
            days = [d for d in days if d in VAL_DAYS]
        elif split in ("train","crop"):
            days = [d for d in days if d not in VAL_DAYS+TEST_DAYS]
        else:
            days = [d for d in days if d in TEST_DAYS]
        while True:
            day = int(rng.choice(days))
            plots = int(rng.integers(1,41))
            cash = int(rng.integers(60,2501))
            if split == "shelf":
                ids = list(SOURCE[season])
            elif split in ("crop","joint"):
                ids = list(rng.choice(KNOWN[season], 2, replace=False))+[rng.choice(NEW[season])]
            else:
                ids = list(rng.choice(KNOWN[season], 3, replace=False))
            key = (season, day, plots, cash, *sorted(ids))
            if key not in unique:
                unique.add(key)
                break
        rng.shuffle(ids)
        result.append(Situation(season,day,cash,plots,tuple(SOURCE[season][k] for k in ids)))
    return result


def dataset(split, n, directory):
    rows = situations(split,n)
    width = max(len(s.offers) for s in rows)+1
    x = np.zeros((n,width,len(ENC.names)), np.float32)
    legal = np.zeros((n,width), bool)
    gains = np.zeros((n,width), int)
    daily = np.zeros((n,width))
    analytical = np.zeros((n,width))
    rng = np.random.default_rng(SPLITS[split]+100)
    with (directory/f"{split}.jsonl").open("w") as file:
        for i,s in enumerate(rows):
            obs, mask = ENC.encode(s)
            x[i,:len(obs)] = obs
            legal[i,:len(mask)] = mask
            for j,o in enumerate(s.offers,1):
                if mask[j]:
                    gains[i,j], dates = execute_batch(o,s.day,s.cash,s.plots)
                    qty = o.quantity(s.cash,s.plots)
                    analytical[i,j] = o.unit_profit(s.day)*qty
                    if len(dates) != o.harvests(s.day) or gains[i,j] != analytical[i,j]:
                        raise ValueError("Calendar and formula disagree")
                    if s.day+o.growth <= 28:
                        daily[i,j] = (o.minimum*o.sell-o.price)*qty/o.growth
                    else:
                        daily[i,j] = -1
            print(json.dumps(dict(season=s.season, day=s.day, cash=s.cash, plots=s.plots,
                                  ids=["hold"]+[o.seed_id for o in s.offers],
                                  legal=mask.tolist(), gains=gains[i,:len(mask)].tolist())),file=file)
    best = (gains == gains.max(axis=1,keepdims=True)) & legal
    # No arbitrary preference between maximizers.
    labels = torch.tensor(best/best.sum(axis=1,keepdims=True),dtype=torch.float32)
    baselines = {k:np.where(legal,v,-np.inf).argmax(axis=1)
                 for k,v in (("random",rng.random(legal.shape)),("first_daily",daily),("exact",analytical))}
    return x, torch.from_numpy(legal), labels, gains, baselines


def metrics(data, choice):
    _, legal, _, gains, _ = data
    idx = np.arange(len(gains))
    if not legal.numpy()[idx,choice].all():
        raise ValueError("Selected an unavailable candidate")
    score = gains[idx,choice]
    gap = gains.max(axis=1)-score
    return dict(regret=float(gap.mean()), optimal=float((gap==0).mean()),
                mean_net=float(score.mean()), loss_rate=float((score<0).mean()),
                regret_p90=float(np.percentile(gap,90)))


def tensors(data, mode, count=None):
    x, legal, labels = data[:3]
    return torch.from_numpy(ENC.ablate(x[:count],mode)), legal[:count], labels[:count]


def logits(net,x,legal):
    return net(x).squeeze(-1).masked_fill(~legal,-1e9)


@torch.inference_mode()
def choose(net, data, mode):
    x, mask, _ = tensors(data,mode)
    return logits(net,x,mask).argmax(dim=1).numpy()


def train(hub, mid, mode, count, seed, training, validation, epochs):
    x,mask,labels = tensors(training,mode,count)
    torch.manual_seed(seed)
    net = scorer(x.shape[-1])
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    start = time.perf_counter()
    history = []
    for epoch in range(epochs):
        total = 0.
        for idx in torch.randperm(count).split(128):
            loss = torch.nn.functional.cross_entropy(logits(net,x[idx],mask[idx]),labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        if epoch == 0 or (epoch+1)%8 == 0 or epoch+1 == epochs:
            val = metrics(validation,choose(net,validation,mode))
            history.append(dict(epoch=epoch+1,ce=total/count,val_regret=val["regret"]))
    stats = dict(history=history,seconds=round(time.perf_counter()-start,4))
    meta = ModelMetadata(mid,"crop_choice",str(net),seed=seed,obs_dim=x.shape[-1],action_dim=1,
                         train_steps=epochs*((count+127)//128),metrics=stats,
                         config=dict(mode=mode, fields=ENC.names, samples=count, lr=.003,
                                     batch_size=128, epochs=epochs, action="score_per_candidate"))
    hub.save_checkpoint(meta,net.state_dict())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("stage",choices=["pilot","train","test"])
    args = p.parse_args()
    if not args.run.isidentifier():
        p.error("Use an identifier as run ID")
    torch.set_num_threads(1)
    pilot = args.stage=="pilot"
    hub = ModelHub(ROOT/"data/experiments/models")
    folder = RUNS/args.run
    folder.mkdir(exist_ok=True,parents=True)
    files = [CATALOG,PRICES,Path(__file__),ROOT/"src/stardeep/ml/crop_choice.py",
             ROOT/"src/stardeep/knowledge/crops.py",ROOT/"src/stardeep/sim/crop_plan.py"]
    manifest = dict(pilot=pilot, torch=str(torch.__version__), numpy=np.__version__, splits=SPLITS,
                    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    path = folder/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        p.error("Source or run mismatch. Use a new run ID.")
    budgets,seeds = ((128,), (11,)) if pilot else (BUDGETS,SEEDS)
    jobs = {f"{args.run}_{m}_{k}_{s}": (m,k,s) for m in MODES for k in budgets for s in seeds}
    if args.stage != "test":
        path.write_text(json.dumps(manifest, indent=2))
        training = dataset("train",max(budgets),folder)
        val = dataset("validation",96 if pilot else 768,folder)
        for mid,(mode,k,seed) in jobs.items():
            if not (hub.model_dir(mid)/"metadata.json").exists():
                train(hub,mid,mode,k,seed,training,val,3 if pilot else 32)
            meta,_ = hub.load_checkpoint(mid)
            print(mid,round(meta.metrics["history"][-1]["val_regret"],2),flush=True)
        return
    if not path.exists() or not all((hub.model_dir(mid)/"metadata.json").exists() for mid in jobs):
        p.error("Finish training before evaluation")
    datasets = {name:dataset(name,1536,folder) for name in ("date","crop","joint","shelf")}
    summary = {}
    for split,data in datasets.items():
        results = {}
        picks = data[-1].copy()
        for mid,(mode,k,seed) in jobs.items():
            meta, ckpt = hub.load_checkpoint(mid)
            net = scorer(len(ENC.names))
            net.load_state_dict(ckpt["model_state"])
            picks[f"{mode}_{k}_{seed}"] = choose(net.eval(),data,mode)
        np.savez_compressed(folder/f"{split}_choices.npz",**picks)
        for name,choice in picks.items():
            key = name if name in data[-1] else name.rsplit("_",1)[0]
            results.setdefault(key,[]).append(metrics(data,choice))
        summary[split] = {}
        for key, runs in results.items():
            row = {k:round(float(np.mean([r[k] for r in runs])),6) for k in runs[0]}
            row["seed_regret"] = [round(r["regret"],4) for r in runs]
            summary[split][key] = row
            print(split,key,round(row["regret"],2),round(row["optimal"],3))
    (folder/"summary.json").write_text(json.dumps(dict(run=args.run,manifest=manifest,
                                                       results=summary),indent=2)+"\n")


if __name__=="__main__":
    main()

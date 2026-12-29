"""K03. Compare learning returns with learning distributions for rule-based valuation."""
import argparse
from dataclasses import asdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from crop_choice import (CATALOG, PRICES, ROOT, RUNS, SEASONS, KNOWN, SOURCE, SPLITS,
                         VAL_DAYS, TEST_DAYS, SEEDS, regular_shop_day, situations)
from stardeep.ml import ModelHub, ModelMetadata
from stardeep.world_model.watering import CareProcess

RISKS = tuple(itertools.product((.45,.60,.75,.90), (0.,.75)))
STREAMS = {"train":130001, "validation":130002, "test":130003}
SIZES = {"train":4096, "validation":768, "test":3072}
FIELDS = ("days/27","p","rho","price/250","sale/320","minimum/3",
          "growth/14","regrow/5","full_care_unit_profit/500")


def exclusions():
    return {(s.season,s.day,s.cash,s.plots) for split in SPLITS
            for s in situations(split, {"train":4096,"validation":768}.get(split,1536))}


def make_rows(split, n, used):
    rng = np.random.default_rng(STREAMS[split])
    care = np.random.default_rng(STREAMS[split]+100)
    rows = []
    for i in range(n):
        season = SEASONS[i%3]
        p,rho = RISKS[i%8]
        valid = [d for d in range(1,29) if regular_shop_day(season,d)]
        if split == "train":
            valid = [d for d in valid if d not in VAL_DAYS+TEST_DAYS]
        else:
            valid = [d for d in valid if d in (TEST_DAYS if split=="test" else VAL_DAYS)]
        while True:
            day = int(rng.choice(valid))
            cash, plots = int(rng.integers(60,2501)), int(rng.integers(1,41))
            key = (season,day,cash,plots)
            if key not in used:
                used.add(key)
                break
        ids = (list(SOURCE[season]) if split=="test" else
               rng.choice(KNOWN[season],3,replace=False).tolist())
        rng.shuffle(ids)
        row = dict(season=season,day=day,cash=cash,plots=plots,ids=ids,p=p,rho=rho)
        if split == "train":
            row["path"] = CareProcess.stationary(p,rho).sample(28-day,care)
        rows.append(row)
    return rows


def encode(rows):
    """Columns 0..M-1 are offers, final column is hold. Only training has observed outcomes."""
    n, m = len(rows), max(len(r["ids"]) for r in rows)
    x = np.zeros((n,m,len(FIELDS)), np.float32)
    qty = np.zeros((n,m))
    pay = np.zeros((n,m,28))
    for i,r in enumerate(rows):
        for j,key in enumerate(r["ids"]):
            o = SOURCE[r["season"]][key]
            qty[i,j] = o.quantity(r["cash"],r["plots"])
            x[i,j] = ((28-r["day"])/27,r["p"],r["rho"],o.price/250,o.sell/320,
                      o.minimum/3,o.growth/14,max(o.regrow,0)/5,o.unit_profit(r["day"])/500)
            pay[i,j] = [o.unit_profit(28-w) for w in range(28)]
    days = torch.tensor([28-r["day"] for r in rows])
    return dict(x=torch.from_numpy(x), days=days, qty=qty, pay=pay,
                rho=np.array([r["rho"] for r in rows]))


def distributions(rows, models):
    lookup = lru_cache(None)(CareProcess.distribution)
    prob = np.zeros((len(rows),28))
    for i,r in enumerate(rows):
        d = 28-r["day"]
        prob[i,:d+1] = lookup(models[r["p"],r["rho"]],d)
    return prob


def values(data, unit):
    # The last action preserves cash. Low-value feasible crops stay visible.
    return np.column_stack([np.where(data["qty"]>0,unit*data["qty"],-np.inf), np.zeros(len(unit))])


def price(data, prob):
    return values(data,np.einsum("ijw,iw->ij",data["pay"],prob))


def network(mode):
    return nn.Sequential(nn.Linear(3 if mode=="count" else len(FIELDS),48),nn.ReLU(),
                         nn.Linear(48,48),nn.ReLU(),nn.Linear(48,28 if mode=="count" else 1))


def predict(net, mode, data, idx):
    x = data["x"][idx]
    if mode=="direct":
        return net(x).squeeze(-1)
    logits = net(x[:,0,:3])
    return logits.masked_fill(torch.arange(28)>data["days"][idx,None], -torch.inf)


@torch.inference_mode()
def evaluate(net,mode,data):
    out = predict(net,mode,data,slice(None))
    if mode=="direct":
        return values(data,out.numpy()*500), None
    prob = out.softmax(dim=1).numpy()
    return price(data,prob), prob


def train(hub, mid, mode, seed, data, paths, val, truth, epochs):
    torch.manual_seed(seed)
    net = network(mode)
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    order = torch.Generator().manual_seed(seed)
    n = len(paths)
    w = np.array([sum(path) for path in paths])
    target = (torch.tensor(w,dtype=torch.long) if mode=="count" else
              torch.tensor(data["pay"][np.arange(n),:,w]/500,dtype=torch.float32))
    history = []
    start = time.perf_counter()
    for epoch in range(1,epochs+1):
        total = 0.
        for idx in torch.randperm(n,generator=order).split(128):
            out = predict(net,mode,data,idx)
            loss_fn = nn.functional.cross_entropy if mode=="count" else nn.functional.mse_loss
            loss = loss_fn(out,target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        if epoch==1 or epoch%8==0 or epoch==epochs:
            scores,_ = evaluate(net,mode,val)
            gap = truth.max(1)-truth[np.arange(len(truth)),scores.argmax(1)]
            history.append(dict(epoch=epoch,loss=total/n,val_regret=float(gap.mean())))
    metrics = dict(history=history, seconds=round(time.perf_counter()-start,4),
                   parameters=sum(p.numel() for p in net.parameters()))
    fields = FIELDS[:3] if mode=="count" else FIELDS
    meta = ModelMetadata(mid,"watering_risk",str(net),seed=seed,obs_dim=len(fields),
                         action_dim=net[-1].out_features, train_steps=epochs*((n+127)//128),
                         config=dict(mode=mode,fields=fields,samples=n,epochs=epochs,batch=128,lr=.003),
                         metrics=metrics)
    hub.save_checkpoint(meta,net.state_dict())


def report(data, oracle, results, folder):
    truth = price(data,oracle)
    raw = dict(truth=truth,oracle=oracle)
    groups = {}
    for name,(scores,prob) in results.items():
        pick = scores.argmax(1)
        net = truth[np.arange(len(truth)),pick]
        if not np.isfinite(net).all():
            raise ValueError("Infeasible decision")
        raw[name] = pick
        if prob is not None:
            np.testing.assert_allclose(prob.sum(1),1,atol=1e-6)
            raw[name+"_pmf"] = prob
        diff = truth.max(1)-net
        key = name.split("_")[0]
        for label,mask in (("all",data["rho"]>=0),("iid",data["rho"]==0),("persistent",data["rho"]>0)):
            gap = diff[mask]
            row = dict(regret=gap.mean(),optimal=(gap<1e-8).mean(),regret_p90=np.percentile(gap,90),
                       mean_net=net[mask].mean(),negative_expected=(net[mask]<-1e-8).mean())
            if prob is not None:
                row["wasserstein_days"] = np.abs((oracle[mask]-prob[mask]).cumsum(1)).sum(1).mean()
            groups.setdefault(label,{}).setdefault(key,[]).append(row)
    np.savez_compressed(folder/"decisions.npz",**raw)
    for label,methods in groups.items():
        for key,runs in methods.items():
            summary = {k:round(float(np.mean([r[k] for r in runs])),6) for k in runs[0]}
            summary["seed_regret"] = [round(float(r["regret"]),4) for r in runs]
            methods[key] = summary
            print(label,key,summary["regret"],summary["optimal"])
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("stage",choices=("pilot","train","test"))
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Use an identifier for the run")
    torch.set_num_threads(1)
    folder = RUNS/args.run
    folder.mkdir(parents=True,exist_ok=True)
    hub = ModelHub(ROOT/"data/experiments/models")
    pilot = args.stage=="pilot"
    seeds = (11,) if pilot else SEEDS
    jobs = {f"{args.run}_{m}_{s}":(m,s) for m in ("direct","count") for s in seeds}
    files = [Path(__file__),ROOT/"scripts/crop_choice.py",CATALOG,PRICES,
             ROOT/"src/stardeep/knowledge/crops.py",ROOT/"src/stardeep/world_model/watering.py"]
    manifest = dict(torch=str(torch.__version__),numpy=np.__version__,pilot=pilot,streams=STREAMS,
                    sizes=dict(train=192,validation=96) if pilot else SIZES, seeds=list(seeds),
                    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    path = folder/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=manifest:
        parser.error("Source or run mismatch")
    if args.stage=="test" and not path.exists():
        parser.error("Train before testing")
    path.write_text(json.dumps(manifest,indent=2))
    used = exclusions()

    def sample(split):
        rows = make_rows(split,manifest["sizes"][split],used)
        dst = folder/f"{split}.jsonl"
        content = "".join(json.dumps(r)+"\n" for r in rows)
        if dst.exists() and dst.read_text()!=content:
            raise ValueError(f"Data mismatch {split}")
        dst.write_text(content)
        return rows

    rows = sample("train")
    val_rows = sample("validation")
    exact = {risk:CareProcess.stationary(*risk) for risk in RISKS}
    if args.stage!="test":
        data,val = encode(rows),encode(val_rows)
        truth = price(val,distributions(val_rows,exact))
        for mid,(mode,seed) in jobs.items():
            if not (hub.model_dir(mid)/"metadata.json").exists():
                train(hub,mid,mode,seed,data,[r["path"] for r in rows],val,truth,3 if pilot else 32)
            print(mid,hub.load_checkpoint(mid)[0].metrics,flush=True)
        return

    fitted = {risk:CareProcess.fit(r["path"] for r in rows if (r["p"],r["rho"])==risk)
              for risk in RISKS}
    independent = {(p,rho):CareProcess.stationary(p,0) for p,rho in RISKS}
    nets,training = {},{}
    for mid,(mode,seed) in jobs.items():
        meta,ckpt = hub.load_checkpoint(mid)
        net = network(mode)
        net.load_state_dict(ckpt["model_state"])
        training[mid] = meta.metrics
        nets[f"{mode}_{seed}"] = (net.eval(),mode)
    tests = sample("test")
    data = encode(tests)
    d = data["days"].numpy()
    pmfs = dict(full=np.eye(28)[d],mean=np.eye(28)[np.floor(d*[r["p"] for r in tests]).astype(int)],
                independent=distributions(tests,independent), empirical=distributions(tests,fitted),
                oracle=distributions(tests,exact))
    results = {name:(price(data,p),p) for name,p in pmfs.items()}
    results.update({name:evaluate(net,mode,data) for name,(net,mode) in nets.items()})
    summary = report(data,pmfs["oracle"],results,folder)
    obj = dict(run=args.run,manifest=manifest,training=training,
               estimates={str(k):asdict(v) for k,v in fitted.items()},results=summary)
    (folder/"summary.json").write_text(json.dumps(obj,indent=2)+"\n")


if __name__=="__main__":
    main()

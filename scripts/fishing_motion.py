"""F07. Fit on F04, freeze simulated predictions, then score an independent live session."""
import argparse
from collections import Counter
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

from phase1_fishing import FISH, RUNS, decide, features, load_policy
from stardeep.sim import VectorizedFishingSim, FishingConfig
from stardeep.sim.fish_motion import MotionBank, PathFishingSim, windows

IDS = ("145", "144", "143", "149", "130", "128")
LEVELS = (2, 6)
METHODS = ("pd", "cem3")
CELLS = [(f, l) for f in IDS for l in LEVELS]
SEED = 107001
STEPS = 1780  # first 20 ticks are the opening fade
N = 256
H = [15, 31]


def records(session, new=False):
    folder = RUNS/session
    expected = {"cem3": "F01a_cem3_11"}
    mids = json.loads((folder/"models.json").read_text())
    if (new and mids != expected) or mids.get("cem3") != expected["cem3"]:
        raise ValueError("Unexpected live policy")
    trials = []
    for i in range(193):
        r = json.loads((folder/f"trial_{i:03d}.json").read_text())
        s = r["summary"]
        if not i:
            if s["method"] != "release" or s["outcome"] != "escaped" or s["decreases"] < 90:
                raise ValueError("Failed negative control")
            continue
        t = np.array(r["trace"])
        if (len(t) != s["ticks"] or s["index"] != i or not np.all(np.diff(t[:, 0]) == 1)
                or not np.array_equal(t[1:, 5], t[:-1, 7]) or not (t[:21, 1] == 508.).all()
                or s["outcome"] != {1: "caught", 0: "escaped"}.get(t[-1, 7], "timeout")
                or (s["outcome"] == "timeout" and len(t) != 1800)):
            raise ValueError(f"Bad trace {i}")
        trials.append((s, t[20:, 1]))
    levels, policies, count = (LEVELS, METHODS, 8) if new else ((0, 5), ("pd","smoke","bc6","cem3"), 4)
    expected = {(f,l,m): count for f in IDS for l in levels for m in policies}
    if Counter((s["fish"],s["level"],s["method"]) for s,_ in trials) != expected:
        raise ValueError("Unbalanced trials")
    return trials


def inputs(f, x):
    code = np.eye(len(IDS))[IDS.index(f)]
    return torch.tensor(np.column_stack((x, np.tile(code, (len(x), 1)))), dtype=torch.float32)


def predictor():
    return nn.Sequential(nn.Linear(3 + len(IDS), 48), nn.ReLU(),
                         nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, 2))


def fit(banks, seed):
    torch.manual_seed(seed)
    net = predictor()
    x = torch.cat([inputs(f, bank.x) for f, bank in banks.items()])
    y = torch.tensor(np.concatenate([bank.moves[:, H] for bank in banks.values()])/100, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    losses = []
    for _ in range(12):
        total = 0.
        for idx in torch.randperm(len(x)).split(512):
            loss = (net(x[idx])-y[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(idx)
        losses.append(round(100*total/len(x), 4))
    return net.eval(), losses


@torch.inference_mode()
def forecast(trials, banks, nets):
    rng = np.random.default_rng(SEED+5)
    stats = {}
    for s, path in trials:
        f = s["fish"]
        x, disp = windows(path)
        x, target = x[::8], disp[::8][:, H]
        y = path[8:-32:8, None]
        predictions = dict(still=np.zeros_like(target), velocity=2*x[:, 1:2]*np.array([16,32]),
                           neighbor=np.median([banks[f].nearest(x,rng)[:, H] for _ in range(9)],axis=0))
        for seed, net in nets.items():
            predictions[f"mlp_{seed}"] = net(inputs(f,x)).numpy()*100
        for name, moves in predictions.items():
            err = np.abs(np.clip(y+moves, 0, 532) - (y+target))
            stats.setdefault(name, []).append(err.mean(axis=0))
    return {name: np.mean(v,axis=0).round(4).tolist() for name,v in stats.items()}


def motion_stats(paths):
    # Equal observation length; early escapes cannot censor this window.
    v = np.diff(np.stack([p[:100] for p in paths]), axis=1)
    return np.array([abs(v[:, :50]).mean(), np.percentile(abs(v), 95),
                     (abs(v) < .2).mean(), (v[:, 1:]*v[:, :-1] < 0).mean()])


def evaluate(model, paths, policy, n):
    lanes = [(FISH[f]["difficulty"], FISH[f]["motion_type"], l) for f,l in CELLS for _ in range(n)]
    cfg = FishingConfig(max_ticks=STEPS, calibrated_contact=model != "legacy")
    if paths is None:
        env = VectorizedFishingSim(len(lanes), cfg, SEED, lanes=lanes, bottom_start=True)
    else:
        env = PathFishingSim(paths, cfg, lanes, SEED)
    ticks = np.zeros(len(lanes), int)
    win = np.zeros(len(lanes), bool)
    alive = np.ones(len(lanes), bool)
    prev = env.fish_pos.copy()
    prefix = []
    while alive.any():
        if len(prefix) < 100:
            prefix.append(env.fish_pos.copy())
        if policy is None:
            error = env.fish_pos + 18 - (env.bar_pos + env.bar_height/2)
            action = .12*error - 1.6*env.bar_speed < 0
        else:
            obs = env.obs6()
            action = decide("cem3", obs, features(obs, env.fish_pos-prev), policy)
        prev = env.fish_pos.copy()
        _, _, term, trunc = env.step(action)
        ticks += alive
        win |= alive & env.last_caught
        alive &= ~(term | trunc)
    return win.reshape(-1,n), ticks.reshape(-1,n), np.stack(prefix,axis=1).reshape(len(IDS),-1,100)


def prepare(out, banks, validation, pilot):
    out.mkdir(parents=True)
    n = 8 if pilot else N
    policy = load_policy("cem3","F01a_cem3_11")
    nets, curves = {}, {}
    for seed in (11,23,47):
        nets[seed], curves[seed] = fit(banks,seed)
        torch.save(nets[seed].state_dict(),out/f"forecast_{seed}.pt")
    summary = dict(seed=SEED, pilot=pilot, repeats=n, cells=CELLS, training_mae=curves,
                   val=forecast(validation,banks,nets), sim={})
    for name in ("legacy","contact","random_blocks","matched"):
        paths = None
        if name in ("random_blocks","matched"):
            paths = np.concatenate([banks[f].generate(n, STEPS, np.random.default_rng(SEED+i+1),
                                                     name == "matched") for i,(f,_) in enumerate(CELLS)])
        summary["sim"][name] = {}
        for method in METHODS:
            win, ticks, starts = evaluate(name, paths, None if method=="pd" else policy, n)
            np.savez_compressed(out/f"{name}_{method}.npz", win=win, active_ticks=ticks)
            summary["sim"][name][method] = win.mean(axis=1).tolist()
        summary["sim"][name]["motion"] = np.stack([motion_stats(x) for x in starts]).round(6).tolist()
        print(name, win.mean(), flush=True)
    return summary


def score(out, dev, live, banks):
    predicted = (out/"predictions.json").read_bytes()
    frozen = json.loads(predicted)
    if frozen["pilot"] or frozen["repeats"] != N:
        raise ValueError("Cannot score pilot")
    prefixes = [p[:100].tobytes() for _,p in dev+live]
    overlap = len(set(prefixes[:len(dev)]) & set(prefixes[len(dev):]))
    if overlap:
        raise ValueError(f"Repeated development prefixes: {overlap}")
    nets = {}
    for seed in (11,23,47):
        net = predictor()
        net.load_state_dict(torch.load(out/f"forecast_{seed}.pt", weights_only=True))
        nets[seed] = net.eval()
    actual = np.array([[np.mean([s["outcome"] == "caught" for s,_ in live
                        if (s["fish"],s["level"],s["method"])==(f,l,m)]) for f,l in CELLS] for m in METHODS])
    motion = np.stack([motion_stats([p for s,p in live if s["fish"]==f]) for f in IDS])
    report = dict(predictions_sha256=hashlib.sha256(predicted).hexdigest(), cells=CELLS,
                  unique_prefixes=len(set(prefixes[len(dev):])), dev_overlap=overlap,
                  live=dict(pd=actual[0].tolist(),cem3=actual[1].tolist(),motion=motion.round(6).tolist()),
                  forecast=forecast(live,banks,nets), validation=frozen["val"], models={})
    # Post-hoc check: can a simple lookup answer the aggregate question more cheaply?
    report["posthoc_lookup_mae"] = {}
    for key in ("fish", "nearest_level", "nearest_level_and_policy"):
        estimate = np.array([[np.mean([s["outcome"] == "caught" for s,_ in dev[:144]
                          if s["fish"] == f and (key == "fish" or s["level"] == (0 if l == 2 else 5))
                          and (key != "nearest_level_and_policy" or s["method"] == m)])
                          for f,l in CELLS] for m in METHODS])
        report["posthoc_lookup_mae"][key] = round(float(np.abs(estimate-actual).mean()),6)
    for name, model in frozen["sim"].items():
        sim = np.array([model[m] for m in METHODS])
        diff = np.abs(sim-actual)
        report["models"][name] = dict(catch_mae=round(float(diff.mean()),6),
            by_policy=diff.mean(axis=1).round(6).tolist(),
            by_fish=diff.reshape(2,6,2).mean(axis=(0,2)).round(6).tolist(),
            motion_mae=abs(model["motion"]-motion).mean(axis=0).round(6).tolist(),
            mean_catch=sim.mean(axis=1).round(6).tolist())
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("stage", choices=["pilot","predict","score"])
    p.add_argument("--live")
    args=p.parse_args()
    if not args.run.isidentifier() or (args.stage=="score" and (not args.live or not args.live.isidentifier())):
        p.error("Use a run identifier. Scoring requires --live SESSION")
    torch.set_num_threads(1)
    out=RUNS/args.run
    dev=records("F04a")
    train, val=dev[:144],dev[144:]
    banks={f:MotionBank([path for s,path in train if s["fish"]==f]) for f in IDS}
    start=time.perf_counter()
    if args.stage=="score":
        report=score(out,dev,records(args.live,True),banks)
        report.update(live_session=args.live,run=args.run)
        dest=out/"summary.json"
    else:
        report=prepare(out,banks,val,args.stage=="pilot")
        dest=out/"predictions.json"
    dest.write_text(json.dumps(report,indent=2)+"\n")
    print(dest,round(time.perf_counter()-start,2),report.get("val",report.get("models")))


if __name__=="__main__":
    main()

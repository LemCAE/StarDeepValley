"""Audit K11 receipts and build a paired, local decision inspector."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math

import torch

from pond_study import ROOT,RUNS,draw,features,teacher,load_net,State
from pond_live import METHODS,verify
from stardeep.agent import TaskOutcome
from stardeep.sim.pond import MARGIN,POND


def read(path):
    return json.loads(path.read_text())


def inspect_trial(t,b,alpha,model):
    problem,s = b.problem(alpha),State.start(b)
    checked = verify(t["initial"],t["trace"],t["decisions"],[TaskOutcome(**r) for r in t["history"]],b,alpha)
    if checked!=t["result"] or not checked["valid"] or checked["overrun"]:
        raise ValueError("Unverified receipt")
    steps = []
    coord = list(b.start)
    t0 = t["initial"]["tick"]
    frames = iter(t["trace"])
    for decision,task in zip(t["decisions"],t["history"],strict=True):
        j = decision["job"]
        if decision["legal"]!=s.legal(problem) or decision["remaining"]!=s.ticks:
            raise ValueError("State mismatch")
        seg = [coord]
        after = None
        for frame in frames:
            after = frame["after"]
            if not frame["ok"] or after["tick"]!=t0+frame["dt"]:
                raise ValueError("Unexpected action")
            t0 = after["tick"]
            if frame["action"]=="move":
                coord = [round(after["x"]/64),round((after["y"]-16)/64)]
                seg.append(coord)
            if t0-t["initial"]["tick"]==b.ticks-s.ticks+task["ticks_elapsed"]:
                break
        if tuple(coord)!=(b.sites+(POND,))[j]:
            raise ValueError("Wrong destination")
        info = dict(job=j,line=seg,dt=task["ticks_elapsed"])
        if model is not None:
            inputs = [torch.from_numpy(v[None]) for v in features(problem,s)]
            scores = model(*inputs)[0]
            if int(scores.argmax())!=j:
                raise ValueError("Checkpoint differs from live policy")
            ranks = teacher(problem,s)
            choices = []
            for k in s.legal(problem):
                best = math.ceil(ranks[k]/5000)/2
                choices.append(dict(job=k,cost=int(problem.times[s.pos,k]),
                                    prob=float(scores.softmax(0)[k]),best=best))
            info["choices"] = sorted(choices,key=lambda r:-r["prob"])
            info.update(time=s.ticks,water=s.water,cap=s.cap)
        steps.append(info)
        s = s.take(problem,j)
        if s.water!=after["water"] or s.ticks!=b.ticks-(t0-t["initial"]["tick"]):
            raise ValueError("Resource model mismatch")
    return dict(steps=steps,**checked)


@torch.inference_mode()
def build(session):
    folder = RUNS/session
    summary = read(folder/"summary.json")
    run = summary["run"]
    raw = (RUNS/run/"live.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=summary["forecast_sha256"]:
        raise ValueError("Forecast changed")
    frozen = json.loads(raw)["rows"]
    model,_ = load_net(run,"goal_11")
    cases = []
    for i,b in enumerate(draw()["live"]):
        item = dict(**asdict(b),runs=[])
        for a in (0,1):
            results = {}
            for method in METHODS:
                t = read(folder/f"{i:03}_{a}_{method}.json")
                v = inspect_trial(t,b,a,model if method=="goal_11" else None)
                pred = frozen[2*i+a]["results"][method]
                if any(pred[k]!=v[k] for k in ("path","count","utility","ticks")):
                    raise ValueError("Live differs from forecast")
                results[method] = v
            item["runs"].append(results)
        cases.append(item)
    payload = json.dumps(dict(cases=cases,margin=MARGIN),separators=(",",":"))
    template = ROOT/"src/stardeep/monitor/static/pond.html"
    out = folder/"K11.html"
    out.write_text(template.read_text(encoding="utf8").replace("/*K11*/null",payload),encoding="utf8")
    print(out)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    args = parser.parse_args()
    if not args.session.isidentifier():
        parser.error("Expected session ID")
    torch.set_num_threads(1)
    build(args.session)

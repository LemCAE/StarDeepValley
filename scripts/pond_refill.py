"""K12. Paired intervention on refill availability, with a constrained planning ceiling."""
import argparse
from dataclasses import asdict
import itertools
import json

import numpy as np
import torch

from pond_study import Board,CELLS,RUNS,GOALS,SEEDS,State,draw,features,teacher,load_net
from stardeep.ml.pond import sequences


def layouts():
    rng = np.random.default_rng(150006)
    used = {b.sites for rows in draw().values() for b in rows}
    conditions = list(itertools.product((320,480,640),(3,4,6),(1,2),(False,True)))
    for i in range(384):
        if i%len(conditions)==0:
            rng.shuffle(conditions)
        while True:
            sites = tuple(sorted(CELLS[j] for j in rng.choice(len(CELLS),6,replace=False)))
            if sites not in used:
                used.add(sites)
                break
        crops = tuple(map(int,rng.permutation([0,1,2,3,*rng.integers(0,4,2)])))
        yield Board(CELLS[int(rng.integers(len(CELLS)))],sites,crops,*conditions[i%len(conditions)])


def ceiling(p,s,dry):
    """Enumerate prefixes independently of the teacher, including the empty prefix."""
    ids = sequences(s.left,7)
    if dry:
        # If refilling at all, do so immediately after using the last unit.
        ids = ids[ids[:,s.water]==6]
    steps = np.arange(1,8)
    filled = (ids==6).cumsum(1)
    n = steps-filled
    time = np.column_stack([p.times[s.pos,ids[:,:1]],p.times[ids[:,:-1],ids[:,1:]]]).cumsum(1)
    ok = (n<=s.cap)&(n<=s.water+40*filled)&(time<=s.ticks)
    ok = np.logical_and.accumulate(ok,axis=1)
    return float((p.prizes[ids].cumsum(1)*ok).max())


@torch.inference_mode()
def play(p,s,net=None,dry=False,depth=None):
    path = []
    while s.legal(p):
        if depth:
            j = int(teacher(p,s,depth).argmax())
        else:
            x,pair = features(p,s)
            scores = net(torch.from_numpy(x[None]),torch.from_numpy(pair[None]))[0]
            if dry and s.water>0:
                scores[6] = -torch.inf
                if not any(k!=6 for k in s.legal(p)):
                    break
            j = int(scores.argmax())
        path.append(j)
        s = s.take(p,j)
    return dict(path=path,utility=float(p.prizes[path].sum()))


def paired(deltas):
    # Same layouts for all goals and training seeds. Resample whole layouts.
    d = np.asarray(deltas)
    values = d.reshape(len(d)//3,-1).mean(1)
    rng = np.random.default_rng(150106)
    means = rng.choice(values,(5000,len(values))).mean(1)
    return dict(mean=float(d.mean()),ci=np.percentile(means,[2.5,97.5]).tolist(),
                wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))


def analyze(rows):
    best = np.array([r["best"] for r in rows])
    dry = np.array([r["dry"] for r in rows])
    utilities = {key:np.array([r["results"][key]["utility"] for r in rows]) for key in rows[0]["results"]}
    if np.any(dry>best) or any(np.any(v>(dry if k.startswith("dry") else best)) for k,v in utilities.items()):
        raise ValueError("Reference inconsistent")
    delta = np.stack([utilities[f"goal_{s}"]-utilities[f"dry_{s}"] for s in SEEDS],1)
    return dict(n=len(rows),gap={k:float((best-v).mean()) for k,v in utilities.items()},
                possible=paired(best-dry),observed=paired(delta),
                by_seed={s:paired(delta[:,i]) for i,s in enumerate(SEEDS)},
                by_water={w:paired(delta[[r["water"]==w for r in rows]]) for w in (1,2)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--run",required=True)
    args = parser.parse_args()
    if not args.session.isidentifier() or not args.run.isidentifier():
        parser.error("Use fresh identifiers")
    torch.set_num_threads(1)
    nets = {s:load_net(args.run,f"goal_{s}")[0] for s in SEEDS}
    folder = RUNS/args.session
    folder.mkdir(parents=True)
    boards = list(layouts())
    rows = []
    for i,b in enumerate(boards):
        for a in GOALS:
            p,s = b.problem(a),State.start(b)
            results = {f"depth{k}":play(p,s,depth=k) for k in (2,3,4)}
            for seed,net in nets.items():
                results[f"goal_{seed}"] = play(p,s,net)
                results[f"dry_{seed}"] = play(p,s,net,dry=True)
            rows.append(dict(board=i,water=b.water,alpha=a,best=ceiling(p,s,False),
                             dry=ceiling(p,s,True),results=results))
    summary = dict(session=args.session,run=args.run,results=analyze(rows))
    (folder/"records.json").write_text(json.dumps(dict(boards=[asdict(b) for b in boards],rows=rows)))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    main()

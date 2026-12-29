"""Recompute F02–F05 from lane CSVs, ModelHub and isolated game logs."""
import argparse
from collections import Counter
import csv
import json

import numpy as np

from phase1_fishing import BASE, METHODS, SEEDS, TRAIN, HELD, RUNS, HUB, cases, model_id
from stardeep.sim.fishing_calibration import errors


def mean(x):
    return round(float(np.mean(x)), 6)


def sim_report(run):
    report = {}
    wins = {}
    for split, start in (("val", "random"), ("test", "random"), ("test", "bottom")):
        primary = split == "test" and start == "random"
        ids = TRAIN + HELD if split == "test" else TRAIN
        layout = cases(ids, 64 if split == "test" else 16)
        seen = np.array([f in TRAIN for f, _, _ in layout])
        for m in (*BASE, *METHODS):
            data = []
            for seed in (SEEDS if m in METHODS else [0]):
                with (RUNS / run / split / f"{start}_{m}_{seed}.csv").open() as file:
                    rows = list(csv.DictReader(file))
                if [(r["fish"], int(r["level"]), int(r["rep"])) for r in rows] != layout:
                    raise ValueError("Mismatched scenario layout")
                data.append([[int(r[k]) for k in ("caught", "timeout", "ticks", "inside", "switches")] for r in rows])
            w, timeout, ticks, inside, switches = np.moveaxis(np.array(data), 2, 0)
            entry = report.setdefault(m, {})
            entry[split+"_"+start] = mean(w)
            if primary:
                wins[m] = w.mean(axis=0)
                entry.update(seed_wins=w.sum(axis=1).tolist(), n=len(layout),
                             seed_sd=round(float(w.mean(axis=1).std()), 6),
                             seen=mean(w[:, seen]), held=mean(w[:, ~seen]),
                             timeout=mean(timeout), inside=mean(inside/ticks), switches=mean(switches/ticks),
                             success_ticks_p10_p50_p90=np.percentile(ticks[w == 1], [10, 50, 90]).tolist(),
                             by_fish={f: mean(w[:, [a == f for a, _, _ in layout]]) for f in ids})
    # Pair policies within scenario. Resample replicates, keeping all 30 strata.
    rng = np.random.default_rng(8102)
    pairs = {}
    for a, b in (("bc6","pd"), ("cem2","pd"), ("cem3","cem2"), ("cem3","pd"),
                 ("cem3","lead6"), ("bc_cem3","cem3")):
        delta = (wins[a]-wins[b]).reshape(64, 30)
        draws = rng.choice(delta.mean(axis=1), size=(5000, 64)).mean(axis=1)
        pairs[a+"-"+b] = dict(delta=mean(delta), conditional_ci95=np.quantile(draws, [.025,.975]).round(6).tolist())
    return report, pairs


def live_report(session, calibration):
    folder = RUNS / session
    rows = list(map(json.loads, (folder / "results.jsonl").read_text().splitlines()))
    neg = rows.pop(0)
    if neg["outcome"] != "escaped" or neg["method"] != "release":
        raise ValueError("Missing negative control")
    methods = list(json.loads((folder / "models.json").read_text())) + ["pd"]
    fish = ["142","129","146","151","800","165"] if calibration else ["145","144","143","149","130","128"]
    levels = [1,3,7,10] if calibration else [0,5]
    counts = Counter((r["fish"], r["level"], r["method"]) for r in rows)
    expected = {(f, l, m): 1 if calibration else 4 for f in fish for l in levels for m in methods}
    if counts != expected:
        raise ValueError(f"Incomplete live run {session}")
    metrics = {}
    speeds = {f: [] for f in fish}
    for idx, r in enumerate(rows, start=1):
        item = json.loads((folder / f"trial_{idx:03d}.json").read_text())
        trace = item["trace"]
        endpoint = {0:"escaped", 1:"caught"}.get(trace[-1][-1], "timeout")
        if (r != item["summary"] or len(trace) != r["ticks"] or endpoint != r["outcome"]
                or (endpoint == "timeout" and len(trace) != 1800)):
            raise ValueError(f"Inconsistent trace {idx}")
        for k, vals in errors(trace, r["level"]).items():
            metrics.setdefault(k, []).append(vals)
        speeds[r["fish"]].extend(abs(np.diff(np.array(trace)[20:, 1])))
    physics = {}
    for k, arr in metrics.items():
        wrong, mae = map(np.concatenate, zip(*arr))
        physics[k] = dict(errors=int(wrong.sum()), samples=len(wrong), rate=mean(wrong),
                          episode_rate=mean([v[0].mean() for v in arr]), pos_mae=mean(mae),
                          max_pos_error=round(float(mae.max()), 6))
    result = {}
    for m in methods:
        group = [r for r in rows if r["method"] == m]
        catches = [r for r in group if r["outcome"] == "caught"]
        result[m] = dict(n=len(group), wins=len(catches), outcomes=dict(Counter(r["outcome"] for r in group)),
                         by_fish={f: sum(r["fish"] == f for r in catches) for f in fish},
                         by_level={l: sum(r["level"] == l for r in catches) for l in levels},
                         median_caught_ticks=float(np.median([r["ticks"] for r in catches])) if catches else None)
    ticks = sum(r["ticks"] for r in rows)
    return dict(session=session, negative=neg, ticks=ticks, decisions_s=round(ticks/sum(r["seconds"] for r in rows), 2),
                physics=physics, methods=result,
                abs_fish_speed_p95={f: round(float(np.percentile(v, 95)), 3) for f,v in speeds.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("live")
    parser.add_argument("calibration")
    args = parser.parse_args()
    sim, pairs = sim_report(args.run)
    training = {}
    for m in METHODS:
        for seed in SEEDS:
            mid = model_id(args.run, m, seed)
            meta = json.loads((HUB.model_dir(mid)/"metadata.json").read_text())
            stats = meta["metrics"]
            if "trace" in stats:
                stats["generation_scores"] = [round(t["mean_score"], 5) for t in stats.pop("trace")]
            training[mid] = stats
    report = dict(run=args.run, manifest=json.loads((RUNS/args.run/"manifest.json").read_text()),
                  training=training, sim=sim, paired=pairs, live=live_report(args.live, False),
                  calibration=live_report(args.calibration, True))
    out = RUNS/args.run/"summary.json"
    out.write_text(json.dumps(report, indent=2))
    print(out)


if __name__ == "__main__":
    main()

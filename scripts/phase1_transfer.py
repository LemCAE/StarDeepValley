"""F06: compare frozen policies before and after conditional contact calibration."""
import argparse
import json

import numpy as np
import torch

from phase1_fishing import RUNS, load_policy, rollout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("session", help="F04 live run with frozen model IDs")
    p.add_argument("output", help="New F06 run ID")
    args = p.parse_args()
    if not args.session.isidentifier() or not args.output.isidentifier():
        p.error("Expected run identifiers")
    torch.set_num_threads(1)
    live = RUNS / args.session
    folder = RUNS / args.output
    folder.mkdir(parents=True, exist_ok=False)
    records = [json.loads(line) for line in (live/"results.jsonl").read_text().splitlines()][1:]
    mids = json.loads((live/"models.json").read_text())
    cells = [(f, l) for f in ("145","144","143","149","130","128") for l in (0,5)]
    rows = [(f,l,i) for i in range(128) for f,l in cells]
    report = dict(live=args.session, models=mids, seed=91001, repeats=128, cells=cells, results={})
    for method in ("pd", *mids):
        policy = None if method == "pd" else load_policy(method, mids[method])
        actual = []
        for f,l in cells:
            group = [r["outcome"] == "caught" for r in records
                     if (r["method"], r["fish"], r["level"]) == (method, f, l)]
            if len(group) != 4:
                raise ValueError("Expected four live trials per cell")
            actual.append(sum(group)/4)
        stats = {"live": actual}
        for calibrated, label in ((False, "legacy"), (True, "boundary")):
            batch = rollout(rows, report["seed"], method, policy, bottom=True, calibrated=calibrated)
            np.savez_compressed(folder/f"{method}_{label}.npz", **batch)
            rates = batch["caught"].reshape(128,-1).mean(axis=0)
            stats[label] = dict(rate=float(rates.mean()), cell_mae=float(abs(rates-actual).mean()),
                                cell_rates=rates.tolist())
            print(method, label, rates.mean(), stats[label]["cell_mae"])
        report["results"][method] = stats
    (folder/"summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

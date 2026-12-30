"""Standalone K08 playback from actual option boundaries and per-action snapshots."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"data/experiments/runs"


def build(session,run):
    folder = RUNS/session
    summary = json.loads((folder/"summary.json").read_text())
    path = RUNS/run/"live.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=summary["forecast_sha256"]:
        raise ValueError("Wrong forecast for session")
    cases = []
    with np.load(path) as predictions:
        for i,points in enumerate(predictions["layouts"]):
            case = dict(points=points.tolist(),methods={})
            for method in summary["results"]:
                trial = json.loads((folder/f"{i:03}_{method}.json").read_text())
                result = trial["result"]
                if not result["valid"]:
                    raise ValueError(f"Cannot show unverified trial {i} {method}")
                start = trial["initial"]["tick"]
                ends = []
                x,y = 58,21
                for a in trial["trace"]:
                    if a["action"]=="move":
                        x = round(a["after"]["x"]/64)
                        y = round((a["after"]["y"]-16)/64)-1
                    if len(a["after"]["wet"])>len(ends):
                        tile = result["stops"][len(ends)]
                        if ([x,y]!=tile or tile not in a["after"]["wet"]
                                or a["after"]["stamina"]!=trial["initial"]["stamina"]-4*(len(ends)+1)):
                            raise ValueError("Inconsistent stance or outcome")
                        ends.append([x,y,a["after"]["tick"]-start])
                if len(ends)!=result["count"] or ends[-1][2]!=result["ticks"]:
                    raise ValueError("Missing harvest preparation step")
                case["methods"][method] = ends
            cases.append(case)
    payload = json.dumps(dict(cases=cases,stats=summary["results"]),separators=(",",":"))
    template = ROOT/"src/stardeep/monitor/static/field.html"
    out = folder/"K08.html"
    out.write_text(template.read_text(encoding="utf8").replace("/*K08*/null",payload),encoding="utf8")
    print(out)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--run",required=True)
    args = parser.parse_args()
    if not args.session.isidentifier() or not args.run.isidentifier():
        parser.error("Use identifiers")
    build(args.session,args.run)

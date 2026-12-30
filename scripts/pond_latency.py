"""Post-hoc CPU timing on K12. Recheck original paths without retraining or selection."""
import argparse
import hashlib
import json
from time import perf_counter_ns

import numpy as np
import torch

from pond_study import RUNS, State, load_net, teacher, features
from pond_refill import layouts


def replay(problem, initial, method, net):
    state = initial
    path = []
    first = None
    start = perf_counter_ns()
    while state.legal(problem):
        if method == "goal_11":
            inputs = [torch.from_numpy(v[None]) for v in features(problem, state)]
            job = int(net(*inputs).argmax())
        else:
            job = int(teacher(problem, state, 4 if method == "depth4" else 7).argmax())
        if not path:
            first = perf_counter_ns() - start
        path.append(job)
        state = state.take(problem, job)
    total = perf_counter_ns() - start
    if first is None:
        raise ValueError("Expected a nonempty K12 task")
    return path, first, total


@torch.inference_mode()
def benchmark(session, output):
    folder = RUNS / session
    run = json.loads((folder / "summary.json").read_text())["run"]
    raw = (folder / "records.json").read_bytes()
    rows = json.loads(raw)["rows"]
    boards = list(layouts())
    net, _ = load_net(run, "goal_11")
    methods = ("goal_11", "depth4", "exact")
    timings = {key: [] for key in methods}
    rng = np.random.default_rng(150107)
    for i in [*range(48), *rng.permutation(len(rows))]:
        row = rows[i]
        b = boards[row["board"]]
        problem, initial = b.problem(row["alpha"]), State.start(b)
        for idx in rng.permutation(len(methods)):
            key = methods[idx]
            path, first, total = replay(problem, initial, key, net)
            if key == "exact":
                if problem.prizes[path].sum() != row["best"]:
                    raise ValueError("K12 ceiling mismatch")
            elif path != row["results"][key]["path"]:
                raise ValueError("K12 path mismatch")
            timings[key].append([int(i), first, total])
    stats = {}
    for key in methods:
        timings[key] = timings[key][48:]
        micros = np.array(timings[key])[:, 1:] / 1000
        stats[key] = dict(zip(("first_us", "episode_us"), np.percentile(micros, [50, 95], axis=0).T.tolist()))
    summary = dict(session=session, run=run, records_sha256=hashlib.sha256(raw).hexdigest(),
                   seed=150107, warmup=48, n=len(rows), threads=torch.get_num_threads(),
                   percentiles=[50, 95], stats=stats)
    out = RUNS / output
    out.mkdir(parents=True)
    (out / "timings.json").write_text(json.dumps(dict(columns=["row", "first_ns", "episode_ns"], data=timings)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("output")
    args = parser.parse_args()
    if not args.session.isidentifier() or not args.output.isidentifier():
        parser.error("Expected session identifiers")
    torch.set_num_threads(1)
    benchmark(args.session, args.output)

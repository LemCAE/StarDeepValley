"""F02/F03: paired first episodes, imitation and direct policy search on CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stardeep.ml import ModelHub, ModelMetadata
from stardeep.sim import FishingConfig, VectorizedFishingSim
from train_fishing_smoke import TinyFishingMLP

RUNS = ROOT / "data/experiments/runs"
CAT = ROOT / "data/knowledge/sdv_1_6_15_catalog.json"
FISH = {f["fish_id"]: f for f in json.loads(CAT.read_text(encoding="utf8"))["fish"]}
TRAIN = ("145", "144", "130", "154", "800")
HELD = ("143", "165", "160", "149", "128")
LEVELS = (0, 5, 10)
SEEDS = (11, 23, 47)
SEARCH = ("cem2", "cem3", "bc_cem3")
BASE = ("random", "rule", "pd", "lead6", "smoke")
METHODS = ("bc6", "bc3", *SEARCH)
SMOKE = "fishing_mlp_smoke_v0"
HUB = ModelHub(ROOT / "data/experiments/models")


def cases(ids, repeats):
    return [(fid, level, i) for i in range(repeats) for fid in ids for level in LEVELS]


def features(obs, delta):
    # Only present/previous observations. Never read the simulator's private target/velocity.
    return np.stack([obs[:, 3] * (568 / 60), obs[:, 2] * 2.5, delta / 5], axis=1).astype(np.float32)


def network(method):
    if method in ("smoke", "bc6"):
        return TinyFishingMLP()
    return nn.Linear(2 if method == "cem2" else 3, 1, bias=False)


def load_policy(method, model_id):
    meta, ckpt = HUB.load_checkpoint(model_id)
    if method != "smoke" and meta.config["method"] != method:
        raise ValueError("Model and policy mismatch")
    model = network(method)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


@torch.inference_mode()
def decide(method, obs, x, model=None):
    if method == "lead6":
        return 0.12 * (x[:, 0] * 60 + 6 * x[:, 2] * 5) - 1.6 * x[:, 1] * 4 < 0
    if method == "population":
        return (x[:, :model.shape[1]] * model).sum(axis=1) > 0
    if method in ("smoke", "bc6"):
        return model(torch.from_numpy(obs)).argmax(dim=1).numpy().astype(bool)
    return model(torch.from_numpy(x[:, :model.in_features])).numpy().ravel() > 0


def rollout(rows, seed, method, model=None, *, demos=None, bottom=False, calibrated=False):
    lanes = [(FISH[fid]["difficulty"], FISH[fid]["motion_type"], level) for fid, level, _ in rows]
    n = len(rows)
    env = VectorizedFishingSim(n, FishingConfig(calibrated_contact=calibrated),
                               seed=seed, lanes=lanes, bottom_start=bottom)
    rng = np.random.default_rng(seed + 500000)
    alive = np.ones(n, bool)
    ticks = np.zeros(n, int)
    inside = np.zeros(n, int)
    switches = np.zeros(n, int)
    caught = np.zeros(n, bool)
    timeout = np.zeros(n, bool)
    last = np.zeros(n, bool)
    prev = env.fish_pos.copy()
    while alive.any():
        obs = env.obs6()
        x = features(obs, env.fish_pos - prev)
        prev = env.fish_pos.copy()
        if method in ("rule", "pd"):
            # Match the original controllers before obs6 rounds to float32.
            err = env.fish_pos + 18 - (env.bar_pos + .5 * env.bar_height)
            action = err < -4 if method == "rule" else .12 * err - 1.6 * env.bar_speed < 0
        elif method == "random":
            action = rng.random(n) < .5
        else:
            action = decide(method, obs, x, model)
        if demos is not None:
            demos.append((obs[alive], x[alive], action[alive]))
        switches += alive & (ticks > 0) & (last != action)
        last = action
        _, _, term, trunc = env.step(action)
        ticks += alive
        inside += alive & env.last_in_bar
        caught |= alive & env.last_caught
        timeout |= alive & trunc
        alive &= ~(term | trunc)
    return dict(caught=caught, timeout=timeout, ticks=ticks, inside=inside, switches=switches)


def fit_bc(method, data, seed):
    obs, x, action = data
    torch.manual_seed(seed)
    model = network(method)
    mlp = method == "bc6"
    opt = torch.optim.Adam(model.parameters(), lr=.003 if mlp else .03)
    inputs = torch.from_numpy(obs if mlp else x)
    labels = torch.from_numpy(action)
    curve = []
    for _ in range(4):
        total = 0.
        for idx in torch.randperm(len(labels)).split(512):
            logits = model(inputs[idx])
            if mlp:
                loss = nn.functional.cross_entropy(logits, labels[idx].long())
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], labels[idx].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        curve.append(total / len(labels))
    return model.eval(), dict(loss=curve, demos=len(labels), epochs=4, batch=512,
                              lr=opt.param_groups[0]["lr"], steps=4 * ((len(labels) + 511) // 512))


def fit_cem(method, seed, warm, pilot):
    dim = 2 if method == "cem2" else 3
    mean = np.zeros(dim)
    if method == "bc_cem3":
        w = warm.weight.detach().numpy()[0]
        mean = w / np.linalg.norm(w)
    sigma = np.ones(dim)
    rng = np.random.default_rng(20000 + seed)
    size = 24
    trace = []
    steps = 0
    for i in range(2 if pilot else 10):
        pop = rng.normal(mean, sigma, (size, dim)).astype(np.float32)
        rows = cases(TRAIN, size)
        batch = rollout(rows, 30000 + seed * 100 + i, "population", np.repeat(pop, 15, axis=0))
        steps += int(batch["ticks"].sum())
        # Each success dominates the tracking and time terms for that episode.
        score = batch["caught"] + .2 * batch["inside"] / batch["ticks"] - .05 * batch["ticks"] / 1800
        elite = pop[np.argsort(score.reshape(size, -1).mean(axis=1))[-6:]]
        mean = .25 * mean + .75 * elite.mean(axis=0)
        sigma = np.maximum(.04, .25 * sigma + .75 * elite.std(axis=0))
        trace.append(dict(mean=mean.tolist(), sigma=sigma.tolist(), wins=int(batch["caught"].sum()),
                          steps=steps, mean_score=float(score.mean())))
    model = network(method)
    with torch.no_grad():
        model.weight.copy_(torch.tensor(mean)[None])
    return model.eval(), dict(trace=trace, population=size, elite=6, episodes=len(trace)*size*15,
                              ticks=steps, steps=len(trace), weights=model.weight.tolist())


def model_id(run, method, seed):
    return f"{run}_{method}_{seed}"


def train(run, pilot):
    demos = []
    rollout(cases(TRAIN, 1 if pilot else 12), 10001, "pd", demos=demos)
    data = tuple(np.concatenate(parts) for parts in zip(*demos))
    np.savez_compressed(RUNS / run / "pd.npz", obs=data[0], x=data[1], action=data[2])
    for seed in SEEDS[:1] if pilot else SEEDS:
        for method in METHODS:
            mid = model_id(run, method, seed)
            if not (HUB.model_dir(mid) / "metadata.json").exists():
                start = time.perf_counter()
                model, stats = (fit_bc(method, data, seed) if method.startswith("bc") and method != "bc_cem3"
                                else fit_cem(method, seed, warm, pilot))
                stats["seconds"] = round(time.perf_counter() - start, 4)
                count = sum(p.numel() for p in model.parameters())
                meta = ModelMetadata(mid, "fishing", str(model), seed=seed,
                                     obs_dim=6 if method == "bc6" else model.in_features,
                                     action_dim=2, train_steps=stats["steps"], metrics=stats,
                                     config=dict(method=method, parameters=count, pilot=pilot, demo_seed=10001))
                HUB.save_checkpoint(meta, model.state_dict())
                print(mid, stats["seconds"], stats.get("loss", stats.get("weights")), flush=True)
            if method == "bc3":
                warm = load_policy(method, mid)


def evaluate(run, split, pilot):
    test = split == "test"
    ids = TRAIN + HELD if test else TRAIN
    rows = cases(ids, 2 if pilot else (64 if test else 16))
    policies = [(m, 0) for m in BASE] + [(m, s) for m in METHODS for s in (SEEDS[:1] if pilot else SEEDS)]
    for start in (["random", "bottom"] if test else ["random"]):
        env_seed = 90002 if start == "bottom" else (90001 if test else 80001)
        for m, seed in policies:
            out = RUNS / run / split / f"{start}_{m}_{seed}.csv"
            if out.exists():
                continue
            mid = SMOKE if m == "smoke" else model_id(run, m, seed)
            policy = load_policy(m, mid) if m in METHODS or m == "smoke" else None
            t = time.perf_counter()
            batch = rollout(rows, env_seed, m, policy, bottom=start == "bottom")
            elapsed = time.perf_counter() - t
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            with tmp.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["method", "seed", "start", "env_seed", "fish", "level", "rep", *batch, "batch_s"])
                for row, values in zip(rows, zip(*batch.values())):
                    writer.writerow([m, seed, start, env_seed, *row, *map(int, values), round(elapsed, 5)])
            tmp.replace(out)
            print(split, start, m, seed, round(batch["caught"].mean(), 4), round(elapsed, 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("stage", choices=["pilot", "train", "test"])
    args = p.parse_args()
    if not args.run.isidentifier():
        p.error("Use a single identifier as run ID")
    torch.set_num_threads(1)
    pilot = args.stage == "pilot"
    folder = RUNS / args.run
    folder.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT / "src/stardeep/sim/fishing_micro.py",
               ROOT / "src/stardeep/sim/fishing_calibration.py", CAT,
               ROOT / "scripts/train_fishing_smoke.py", HUB.model_dir(SMOKE) / "weights.pt"]
    manifest = dict(pilot=pilot, torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                    sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        p.error("Run configuration changed, use a new run ID")
    if args.stage == "test":
        if not path.exists() or len(list((folder / "val").glob("*.csv"))) != len(BASE)+len(SEEDS)*len(METHODS):
            p.error("Finish validation before the test")
        evaluate(args.run, "test", False)
    else:
        path.write_text(json.dumps(manifest, indent=2))
        train(args.run, pilot)
        evaluate(args.run, "val", pilot)


if __name__ == "__main__":
    main()

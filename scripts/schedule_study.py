"""S18 offline study: when is learning the residual value beyond depth-4 search worthwhile?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from stardeep.ml.schedule import SCALE, SetResidualNet, encode_state_and_candidates
from stardeep.sim.schedule import (
    END_DAY_ACTION,
    ExactDPSolver,
    ScheduleScenario,
    build_exogenous_table,
    eval_policy_paired,
    generate_scenario,
    greedy_action,
    initial_state,
    iterative_deepening_action,
    legal_actions,
    sample_transition_paired,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data/experiments/runs"
ALPHAS = (0.0, 0.5, 1.0)


def _split_scenarios(
    stream_seed: int,
    n_orders: int,
    budget_h: int,
    stochastic: bool,
    count: int,
    exclude_keys: set[tuple],
    id_offset: int = 0,
) -> list[ScheduleScenario]:
    rng = np.random.default_rng(stream_seed)
    out: list[ScheduleScenario] = []
    idx = 0
    while len(out) < count:
        sc = generate_scenario(rng, id_offset + idx, n_orders, budget_h, stochastic)
        idx += 1
        k = sc.order_multiset_key()
        if k in exclude_keys:
            continue
        exclude_keys.add(k)
        out.append(sc)
    return out


def _collect_dataset(
    scenarios: list[ScheduleScenario],
    *,
    teacher_depth: int,
    exo_seed: int,
    mix_explore_prob: float = 0.2,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]:
    """Collect (feat, q_star, q4, best_idx, weight) with 80% teacher / 20% legal exploration."""
    rng = np.random.default_rng(exo_seed)
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]] = []
    for sc in scenarios:
        tbl = build_exogenous_table(rng)
        for alpha in ALPHAS:
            s = initial_state(sc)
            sc_samples = []
            while s.day < 2:
                # Fresh caches — teacher and shallow solver never share state cache.
                teacher = ExactDPSolver(sc, alpha)
                q_star_map = teacher.q_all(s, teacher_depth)
                shallow4 = ExactDPSolver(sc, alpha)
                q4_map = shallow4.q_all(s, 4)
                shallow2 = ExactDPSolver(sc, alpha)
                q2_map = shallow2.q_all(s, 2)
                feat, acts = encode_state_and_candidates(sc, s, alpha, q4_map)
                feat_q2, _ = encode_state_and_candidates(sc, s, alpha, q2_map)
                q_star = np.array([q_star_map[a] for a in acts], dtype=np.float32)
                q4 = np.array([q4_map[a] for a in acts], dtype=np.float32)
                q2 = np.array([q2_map[a] for a in acts], dtype=np.float32)
                best_idx = int(np.argmax(q_star))
                sc_samples.append((feat, feat_q2, q_star, q4, q2, best_idx))
                if rng.random() < mix_explore_prob and len(acts) > 1:
                    chosen = acts[int(rng.integers(0, len(acts)))]
                else:
                    chosen = acts[best_idx]
                s, _, _ = sample_transition_paired(sc, s, chosen, alpha, tbl)
            if sc_samples:
                # Equal weight per root scenario × alpha regardless of trajectory length.
                w = 1.0 / len(sc_samples)
                for feat, feat_q2, q_star, q4, q2, best_idx in sc_samples:
                    samples.append((feat, feat_q2, q_star, q4, q2, best_idx, w))
    return samples


def _train_model(
    mode: str,
    train_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, float]],
    *,
    seed: int,
    hidden: int = 48,
    epochs: int = 24,
    lr: float = 2e-3,
) -> SetResidualNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SetResidualNet(hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    huber = nn.HuberLoss(reduction="mean")
    ce = nn.CrossEntropyLoss()
    idxs = np.arange(len(train_data))

    for _ in range(epochs):
        rng.shuffle(idxs)
        opt.zero_grad()
        batch_loss = torch.tensor(0.0)
        batch_n = 0
        for i in idxs:
            feat, feat_q2, q_star, q4, q2, best_idx, w = train_data[int(i)]
            x = torch.from_numpy(feat_q2 if mode == "res_q2" else feat)
            pred = model(x)
            if mode == "res_q4":
                target = torch.from_numpy((q_star - q4) / SCALE)
                loss = huber(pred, target) * float(w)
            elif mode == "res_q2":
                target = torch.from_numpy((q_star - q2) / SCALE)
                loss = huber(pred, target) * float(w)
            elif mode == "direct_q":
                target = torch.from_numpy(q_star / SCALE)
                loss = huber(pred, target) * float(w)
            elif mode == "bc":
                target = torch.tensor([best_idx], dtype=torch.long)
                loss = ce(pred.unsqueeze(0), target) * float(w)
            else:
                raise ValueError(mode)
            batch_loss = batch_loss + loss
            batch_n += 1
            if batch_n >= 64:
                (batch_loss / batch_n).backward()
                opt.step()
                opt.zero_grad()
                batch_loss = torch.tensor(0.0)
                batch_n = 0
        if batch_n > 0:
            (batch_loss / batch_n).backward()
            opt.step()
    model.eval()
    return model


def _make_policy(kind: str, model: SetResidualNet | None = None, time_limit_ms: float = 10.0):
    def _fn(sc: ScheduleScenario, s, alpha: float) -> tuple[int, bool]:
        if kind == "greedy":
            return greedy_action(sc, s, alpha), False
        if kind in ("depth2", "depth4", "depth6"):
            d = int(kind[-1])
            t0 = time.perf_counter()
            solver = ExactDPSolver(sc, alpha)
            try:
                a, _ = solver.best_action(s, d, deadline=t0 + time_limit_ms / 1000.0)
                return a, False
            except TimeoutError:
                return greedy_action(sc, s, alpha), True
        if kind == "id_10ms":
            a, _, to, _, _ = iterative_deepening_action(sc, s, alpha, time_limit_ms=time_limit_ms, max_depth=8)
            return a, to
        if kind in ("res_q4", "res_q2", "direct_q", "bc"):
            assert model is not None
            t0 = time.perf_counter()
            q_base_map = None
            if kind in ("res_q4", "res_q2"):
                base_d = 4 if kind == "res_q4" else 2
                solver = ExactDPSolver(sc, alpha)
                try:
                    q_base_map = solver.q_all(s, base_d, deadline=t0 + time_limit_ms / 1000.0)
                except TimeoutError:
                    return greedy_action(sc, s, alpha), True
            feat, acts = encode_state_and_candidates(sc, s, alpha, q_base_map)
            with torch.no_grad():
                scores = model(torch.from_numpy(feat)).numpy()
            if kind in ("res_q4", "res_q2"):
                qb_arr = np.array([q_base_map[a] for a in acts], dtype=np.float32)
                idx = int(np.argmax(qb_arr + scores * SCALE))
            else:
                idx = int(np.argmax(scores))
            to = (time.perf_counter() - t0) * 1000.0 > time_limit_ms
            return acts[idx], to
        raise ValueError(kind)
    return _fn


def _paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 161806) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = diffs[idx].mean()
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--n-train", type=int, default=64)
    parser.add_argument("--n-val", type=int, default=24)
    parser.add_argument("--n-confirm", type=int, default=48)
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--time-limit-ms", type=float, default=10.0)
    parser.add_argument("--seeds", type=str, default="11,23,47")
    args = parser.parse_args()

    torch.set_num_threads(1)
    out_dir = RUNS / args.session
    out_dir.mkdir(parents=True, exist_ok=False)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    t_all = time.perf_counter()
    # Main cell from PROGRAM.md#s18: n=10, H=6, stochastic=True (plus n=6, H=6 sanity).
    seen_keys: set[tuple] = set()
    train_sc = _split_scenarios(161802, n_orders=6, budget_h=6, stochastic=True, count=args.n_train, exclude_keys=seen_keys, id_offset=0)
    val_sc = _split_scenarios(161803, n_orders=6, budget_h=6, stochastic=True, count=args.n_val, exclude_keys=seen_keys, id_offset=10000)
    conf_sc_6 = _split_scenarios(161804, n_orders=6, budget_h=6, stochastic=True, count=args.n_confirm, exclude_keys=seen_keys, id_offset=20000)
    conf_sc_10 = _split_scenarios(1618041, n_orders=10, budget_h=6, stochastic=True, count=args.n_confirm, exclude_keys=seen_keys, id_offset=30000)

    print(f"[S18] collecting teacher data ({len(train_sc)} n=6 roots, teacher_depth=8)...", flush=True)
    t0 = time.perf_counter()
    train_data = _collect_dataset(train_sc, teacher_depth=8, exo_seed=1618021)
    print(f"[S18] collected {len(train_data)} state samples in {time.perf_counter() - t0:.1f}s", flush=True)

    models: dict[str, dict[int, SetResidualNet]] = {"res_q4": {}, "res_q2": {}, "direct_q": {}, "bc": {}}
    for mode in ("res_q4", "res_q2", "direct_q", "bc"):
        for sd in seeds:
            tm = time.perf_counter()
            models[mode][sd] = _train_model(mode, train_data, seed=sd, epochs=args.epochs)
            print(f"[S18] trained {mode} seed={sd} in {time.perf_counter() - tm:.1f}s", flush=True)

    def eval_cell(label: str, scs: list[ScheduleScenario], exo_seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(exo_seed)
        exo_by_sc = [[build_exogenous_table(rng) for _ in range(args.rollouts)] for _ in scs]
        summary: dict[str, Any] = {"label": label, "n_roots": len(scs), "methods": {}}
        per_root_scores: dict[str, np.ndarray] = {}

        for kind in ("greedy", "depth2", "depth4", "id_10ms"):
            fn = _make_policy(kind, time_limit_ms=args.time_limit_ms)
            r_scores = []
            timeouts = 0
            for sc, exos in zip(scs, exo_by_sc):
                a_scores = []
                for alpha in ALPHAS:
                    res = eval_policy_paired(sc, alpha, fn, exos)
                    a_scores.append(res["mean_utility"])
                    timeouts += res["timeouts"]
                r_scores.append(float(np.mean(a_scores)))
            arr = np.array(r_scores)
            per_root_scores[kind] = arr
            summary["methods"][kind] = {"mean": float(arr.mean()), "std": float(arr.std()), "timeouts": timeouts}

        for mode in ("res_q4", "res_q2", "direct_q", "bc"):
            seed_means = []
            seed_arrs = []
            seed_tos = 0
            for sd in seeds:
                fn = _make_policy(mode, models[mode][sd], time_limit_ms=args.time_limit_ms)
                r_scores = []
                for sc, exos in zip(scs, exo_by_sc):
                    a_scores = []
                    for alpha in ALPHAS:
                        res = eval_policy_paired(sc, alpha, fn, exos)
                        a_scores.append(res["mean_utility"])
                        seed_tos += res["timeouts"]
                    r_scores.append(float(np.mean(a_scores)))
                arr = np.array(r_scores)
                seed_arrs.append(arr)
                seed_means.append(float(arr.mean()))
            avg_arr = np.mean(seed_arrs, axis=0)
            per_root_scores[mode] = avg_arr
            summary["methods"][mode] = {
                "mean": float(avg_arr.mean()),
                "std": float(avg_arr.std()),
                "seed_means": {str(sd): m for sd, m in zip(seeds, seed_means)},
                "timeouts": seed_tos,
            }

        best_non_ml = max(("greedy", "depth2", "depth4", "id_10ms"), key=lambda k: summary["methods"][k]["mean"])
        summary["best_non_ml"] = best_non_ml
        summary["paired_vs_best_non_ml"] = {}
        for mode in ("res_q4", "res_q2", "direct_q", "bc"):
            mean_d, lo, hi = _paired_bootstrap_ci(per_root_scores[mode] - per_root_scores[best_non_ml])
            summary["paired_vs_best_non_ml"][mode] = {"mean_diff": mean_d, "ci95": [lo, hi]}
        return summary

    val_res = eval_cell("val_n6_h6_stoch", val_sc, 1618031)
    c6_res = eval_cell("confirm_n6_h6_stoch", conf_sc_6, 1618042)
    c10_res = eval_cell("confirm_n10_h6_stoch", conf_sc_10, 1618043)

    report = {
        "session": args.session,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "config": vars(args),
        "train_samples": len(train_data),
        "cells": {"val_n6": val_res, "confirm_n6": c6_res, "confirm_n10": c10_res},
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k, cell in report["cells"].items():
        print(f"[S18 {k}] best_non_ml={cell['best_non_ml']}({cell['methods'][cell['best_non_ml']]['mean']:.2f}) "
              f"res_q4={cell['methods']['res_q4']['mean']:.2f} "
              f"res_q2={cell['methods']['res_q2']['mean']:.2f} "
              f"direct_q={cell['methods']['direct_q']['mean']:.2f} "
              f"bc={cell['methods']['bc']['mean']:.2f} "
              f"diff(res_q2)={cell['paired_vs_best_non_ml']['res_q2']}", flush=True)


if __name__ == "__main__":
    main()

"""S18b independent replication: fixes Q4 train/inference mismatch, excludes ALL S18a/pilot layouts, locks baseline on val, saves checkpoints & per-root results."""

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
    ExactDPSolver,
    ScheduleScenario,
    build_exogenous_table,
    eval_policy_paired,
    generate_scenario,
    greedy_action,
    initial_state,
    iterative_deepening_action,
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


def _build_historical_exclusion_set() -> set[tuple]:
    """Reconstruct ALL scenario multiset keys used in S18pilot and S18a so S18b is strictly disjoint."""
    keys: set[tuple] = set()
    # S18a & S18pilot seeds (64/24/48 and 16/8/16 on streams 161802, 161803, 161804, 1618041).
    for (nt, nv, nc) in ((64, 24, 48), (16, 8, 16)):
        local_keys: set[tuple] = set()
        _split_scenarios(161802, 6, 6, True, nt, local_keys, 0)
        _split_scenarios(161803, 6, 6, True, nv, local_keys, 10000)
        _split_scenarios(161804, 6, 6, True, nc, local_keys, 20000)
        _split_scenarios(1618041, 10, 6, True, nc, local_keys, 30000)
        keys |= local_keys
    return keys


def _collect_dataset(
    scenarios: list[ScheduleScenario],
    *,
    teacher_depth: int,
    exo_seed: int,
    mix_explore_prob: float = 0.2,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]]:
    """Collect (feat_no_q, feat_q2, feat_q4, q_star, q4, q2, best_idx, weight).

    FIX (R2 / S18b): direct_q and bc receive feat_no_q (q_map=None) at BOTH training AND inference!
    """
    rng = np.random.default_rng(exo_seed)
    samples = []
    for sc in scenarios:
        tbl = build_exogenous_table(rng)
        for alpha in ALPHAS:
            s = initial_state(sc)
            sc_samples = []
            while s.day < 2:
                teacher = ExactDPSolver(sc, alpha)
                q_star_map = teacher.q_all(s, teacher_depth)
                shallow4 = ExactDPSolver(sc, alpha)
                q4_map = shallow4.q_all(s, 4)
                shallow2 = ExactDPSolver(sc, alpha)
                q2_map = shallow2.q_all(s, 2)
                feat_no_q, acts = encode_state_and_candidates(sc, s, alpha, None)
                feat_q2, _ = encode_state_and_candidates(sc, s, alpha, q2_map)
                feat_q4, _ = encode_state_and_candidates(sc, s, alpha, q4_map)
                q_star = np.array([q_star_map[a] for a in acts], dtype=np.float32)
                q4 = np.array([q4_map[a] for a in acts], dtype=np.float32)
                q2 = np.array([q2_map[a] for a in acts], dtype=np.float32)
                best_idx = int(np.argmax(q_star))
                sc_samples.append((feat_no_q, feat_q2, feat_q4, q_star, q4, q2, best_idx))
                if rng.random() < mix_explore_prob and len(acts) > 1:
                    chosen = acts[int(rng.integers(0, len(acts)))]
                else:
                    chosen = acts[best_idx]
                s, _, _ = sample_transition_paired(sc, s, chosen, alpha, tbl)
            if sc_samples:
                w = 1.0 / len(sc_samples)
                for row in sc_samples:
                    samples.append((*row, w))
    return samples


def _train_model(
    mode: str,
    train_data: list,
    *,
    seed: int,
    hidden: int = 48,
    epochs: int = 20,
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
            feat_no_q, feat_q2, feat_q4, q_star, q4, q2, best_idx, w = train_data[int(i)]
            if mode == "res_q4":
                x = torch.from_numpy(feat_q4)
                target = torch.from_numpy((q_star - q4) / SCALE)
                loss = huber(model(x), target) * float(w)
            elif mode == "res_q2":
                x = torch.from_numpy(feat_q2)
                target = torch.from_numpy((q_star - q2) / SCALE)
                loss = huber(model(x), target) * float(w)
            elif mode == "direct_q":
                x = torch.from_numpy(feat_no_q)
                target = torch.from_numpy(q_star / SCALE)
                loss = huber(model(x), target) * float(w)
            elif mode == "bc":
                x = torch.from_numpy(feat_no_q)
                target = torch.tensor([best_idx], dtype=torch.long)
                loss = ce(model(x).unsqueeze(0), target) * float(w)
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
        if kind in ("depth2", "depth4"):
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
            if to:
                # Unified timeout fallback: fall back to greedy whenever time budget exceeded!
                return greedy_action(sc, s, alpha), True
            return acts[idx], False
        raise ValueError(kind)
    return _fn


def _paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 161816) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = diffs[idx].mean()
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", default="S18b")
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
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    t_all = time.perf_counter()
    hist_keys = _build_historical_exclusion_set()
    seen_keys = set(hist_keys)
    # Brand-new disjoint streams for S18b (161811..1618141).
    train_sc = _split_scenarios(161812, n_orders=6, budget_h=6, stochastic=True, count=args.n_train, exclude_keys=seen_keys, id_offset=100000)
    val_sc = _split_scenarios(161813, n_orders=6, budget_h=6, stochastic=True, count=args.n_val, exclude_keys=seen_keys, id_offset=110000)
    conf_sc_6 = _split_scenarios(161814, n_orders=6, budget_h=6, stochastic=True, count=args.n_confirm, exclude_keys=seen_keys, id_offset=120000)
    conf_sc_10 = _split_scenarios(1618141, n_orders=10, budget_h=6, stochastic=True, count=args.n_confirm, exclude_keys=seen_keys, id_offset=130000)

    overlap_check = len(hist_keys & {sc.order_multiset_key() for sc in (train_sc + val_sc + conf_sc_6 + conf_sc_10)})
    assert overlap_check == 0, f"Overlap detected: {overlap_check}"

    print(f"[S18b] excluded {len(hist_keys)} historical keys (overlap=0); collecting teacher data...", flush=True)
    t0 = time.perf_counter()
    train_data = _collect_dataset(train_sc, teacher_depth=8, exo_seed=1618121)
    print(f"[S18b] collected {len(train_data)} state samples in {time.perf_counter() - t0:.1f}s", flush=True)

    models: dict[str, dict[int, SetResidualNet]] = {"res_q4": {}, "res_q2": {}, "direct_q": {}, "bc": {}}
    for mode in ("res_q4", "res_q2", "direct_q", "bc"):
        for sd in seeds:
            tm = time.perf_counter()
            m = _train_model(mode, train_data, seed=sd, epochs=args.epochs)
            models[mode][sd] = m
            torch.save(m.state_dict(), ckpt_dir / f"{mode}_seed{sd}.pt")
            print(f"[S18b] trained {mode} seed={sd} in {time.perf_counter() - tm:.1f}s", flush=True)

    def eval_cell(label: str, scs: list[ScheduleScenario], exo_seed: int, locked_baseline: str | None = None) -> tuple[dict[str, Any], dict[str, list[float]]]:
        rng = np.random.default_rng(exo_seed)
        exo_by_sc = [[build_exogenous_table(rng) for _ in range(args.rollouts)] for _ in scs]
        summary: dict[str, Any] = {"label": label, "n_roots": len(scs), "methods": {}}
        per_root_scores: dict[str, np.ndarray] = {}
        per_root_export: dict[str, list[float]] = {}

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
            per_root_export[kind] = [round(float(x), 4) for x in arr]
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
            per_root_export[mode] = [round(float(x), 4) for x in avg_arr]
            summary["methods"][mode] = {
                "mean": float(avg_arr.mean()),
                "std": float(avg_arr.std()),
                "seed_means": {str(sd): m for sd, m in zip(seeds, seed_means)},
                "timeouts": seed_tos,
            }

        # Lock baseline strictly from validation set; never pick post-hoc on confirmation set!
        base = locked_baseline or max(("greedy", "depth2", "depth4", "id_10ms"), key=lambda k: summary["methods"][k]["mean"])
        summary["locked_baseline"] = base
        summary["paired_vs_locked_baseline"] = {}
        for mode in ("res_q4", "res_q2", "direct_q", "bc"):
            mean_d, lo, hi = _paired_bootstrap_ci(per_root_scores[mode] - per_root_scores[base])
            summary["paired_vs_locked_baseline"][mode] = {"mean_diff": mean_d, "ci95": [lo, hi]}
        return summary, per_root_export

    val_res, val_pr = eval_cell("val_n6_h6_stoch", val_sc, 1618131, locked_baseline=None)
    locked_base = val_res["locked_baseline"]
    print(f"[S18b] validation locked strong baseline: {locked_base}", flush=True)
    c6_res, c6_pr = eval_cell("confirm_n6_h6_stoch", conf_sc_6, 1618142, locked_baseline=locked_base)
    c10_res, c10_pr = eval_cell("confirm_n10_h6_stoch", conf_sc_10, 1618143, locked_baseline=locked_base)

    report = {
        "session": args.session,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "config": vars(args),
        "historical_keys_excluded": len(hist_keys),
        "overlap_count": overlap_check,
        "locked_baseline": locked_base,
        "train_samples": len(train_data),
        "input_consistency_fix": "direct_q and bc trained and evaluated with q_map=None (no Q4 leakage/zero mismatch)",
        "timeout_fallback": "unified greedy fallback on all methods exceeding time_limit_ms",
        "cells": {"val_n6": val_res, "confirm_n6": c6_res, "confirm_n10": c10_res},
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "per_root.json").write_text(json.dumps({"val_n6": val_pr, "confirm_n6": c6_pr, "confirm_n10": c10_pr}, indent=2), encoding="utf-8")
    for k, cell in report["cells"].items():
        print(
            f"[S18b {k}] base={cell['locked_baseline']}({cell['methods'][cell['locked_baseline']]['mean']:.2f}) "
            f"res_q2={cell['methods']['res_q2']['mean']:.2f} "
            f"res_q4={cell['methods']['res_q4']['mean']:.2f} "
            f"direct_q={cell['methods']['direct_q']['mean']:.2f} "
            f"bc={cell['methods']['bc']['mean']:.2f} "
            f"diff(res_q2)={cell['paired_vs_locked_baseline']['res_q2']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

"""Minimal ML engineering smoke test (NOT a final RL algorithm result).

Proves the complete pipeline end-to-end on GPU (if CUDA available):
1. Collect expert trajectories from PDFishing on FishingMicroSimulator.
2. Build TrajectoryDataset & sample batches.
3. Train a tiny 2-layer MLP (PyTorch forward + backward + optimizer step).
4. Save checkpoint + metadata via ModelHub.
5. Reload checkpoint into LearnedFishingStub ("MLPFishing").
6. Hot-swap into SkillRegistry and run inside AgentRuntime against MockBridgeServer.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stardeep.agent import AgentRuntime, FixedGoalStrategy, SingleSkillTaskPlanner
from stardeep.client import StarDeepBridgeClient
from stardeep.client.mock_server import MockBridgeServer
from stardeep.env import RealStardewEnv
from stardeep.ml import (
    ModelHub,
    ModelMetadata,
    TrajectoryDataset,
    extract_fishing_action_from_dict,
    extract_fishing_obs_from_dict,
    fishing_state_to_obs,
)
from stardeep.protocol import GameState, ObservationScope
from stardeep.recording import TrajectoryHeader, TrajectoryRecorder, TrajectoryStep
from stardeep.sim import FishingConfig, FishingMicroSimulator
from stardeep.skills import LearnedFishingStub, PDFishing, create_default_registry


class TinyFishingMLP(nn.Module):
    def __init__(self, obs_dim: int = 6, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def collect_expert_dataset(out_path: Path, episodes: int = 24, seed: int = 100) -> int:
    expert = PDFishing()
    total_steps = 0
    with TrajectoryRecorder(
        out_path,
        header=TrajectoryHeader(
            env_name="FishingMicroSimulator",
            policy_name="PDFishing",
            trajectory_source="expert",
            seed=seed,
        ),
    ) as rec:
        for ep in range(episodes):
            diff = 25.0 + (ep % 6) * 10.0
            lvl = ep % 5
            sim = FishingMicroSimulator(FishingConfig(difficulty=diff, fishing_level=lvl, max_ticks=1200), seed=seed + ep)
            expert.reset()
            for t in range(1200):
                st = GameState(tick=t, observation_scope=ObservationScope.FISHING, fishing=sim.state.model_copy(deep=True))
                act = expert.select_action(st)
                hold = bool(act.params.get("hold", False))
                next_f, rew, term, trunc, info = sim.step(hold)
                next_st = GameState(tick=t + 1, observation_scope=ObservationScope.FISHING, fishing=next_f)
                rec.record(
                    TrajectoryStep(
                        episode_id=ep + 1,
                        step_index=t + 1,
                        tick=t + 1,
                        duration_ticks=1,
                        state=st.model_dump(mode="json"),
                        action=act.model_dump(mode="json"),
                        reward=rew,
                        next_state=next_st.model_dump(mode="json"),
                        terminated=term,
                        truncated=trunc,
                        skill_name="fishing",
                    )
                )
                total_steps += 1
                if term or trunc:
                    break
    return total_steps


def main() -> None:
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ML Smoke] torch={torch.__version__}, cuda_available={torch.cuda.is_available()}, device={device}", flush=True)
    if torch.cuda.is_available():
        print(f"[ML Smoke] GPU={torch.cuda.get_device_name(0)}", flush=True)

    # 1. Collect expert data & load TrajectoryDataset
    demo_path = ROOT / "data" / "trajectories" / "smoke_pd_expert_fishing.jsonl"
    n_collected = collect_expert_dataset(demo_path, episodes=24, seed=100)
    ds = TrajectoryDataset(
        [demo_path],
        obs_fn=extract_fishing_obs_from_dict,
        action_fn=extract_fishing_action_from_dict,
    )
    print(f"[ML Smoke] Dataset loaded: {len(ds)} transitions (collected={n_collected})", flush=True)

    # 2. Train tiny MLP (forward + backward + optimizer)
    model = TinyFishingMLP(obs_dim=6, hidden=64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.perf_counter()
    losses = []
    train_steps = 0
    for epoch in range(4):
        ep_loss = 0.0
        batches = 0
        for batch in ds.iter_batches(batch_size=256, shuffle=True, seed=seed + epoch):
            x = torch.from_numpy(batch["obs"]).to(device)
            y = torch.from_numpy(batch["actions"]).long().to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            batches += 1
            train_steps += 1
        losses.append(round(ep_loss / max(1, batches), 5))
    train_sec = time.perf_counter() - t0
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    print(f"[ML Smoke] Trained {train_steps} steps in {train_sec:.2f}s, losses={losses}, peak_vram_mb={vram_mb}", flush=True)

    # 3. Save checkpoint via ModelHub
    hub = ModelHub(ROOT / "data" / "experiments" / "models")
    meta = ModelMetadata(
        model_id="fishing_mlp_smoke_v0",
        skill_name="fishing",
        arch="TinyFishingMLP(6->64->64->2)",
        seed=seed,
        obs_dim=6,
        action_dim=2,
        train_steps=train_steps,
        metrics={"losses": losses, "train_sec": round(train_sec, 3), "peak_vram_mb": vram_mb, "device": str(device)},
        config={"epochs": 4, "batch_size": 256, "lr": 3e-3},
    )
    ckpt_path = hub.save_checkpoint(meta, model.state_dict(), optimizer_state=opt.state_dict())

    # 4. Reload checkpoint & evaluate on independent held-out sim seeds (not seen in training!)
    loaded_meta, ckpt = hub.load_checkpoint("fishing_mlp_smoke_v0", map_location="cpu")
    eval_model = TinyFishingMLP(obs_dim=6, hidden=64)
    eval_model.load_state_dict(ckpt["model_state"])
    eval_model.eval()

    def policy_fn(state: GameState) -> bool:
        obs = torch.tensor([fishing_state_to_obs(state)], dtype=torch.float32)
        with torch.no_grad():
            logits = eval_model(obs)
            return int(torch.argmax(logits, dim=-1).item()) == 1

    # Held-out sim evaluation (20 unseen seeds)
    wins = 0
    for s in range(500, 520):
        sim = FishingMicroSimulator(FishingConfig(difficulty=42.0, fishing_level=2), seed=s)
        for _ in range(1500):
            st = GameState(fishing=sim.state)
            _, _, term, trunc, info = sim.step(policy_fn(st))
            if term or trunc:
                if info["caught"]:
                    wins += 1
                break

    # 5. Hot-swap into SkillRegistry & execute through AgentRuntime over TCP!
    skills = create_default_registry()
    skills.register(LearnedFishingStub("MLPFishing", model_fn=policy_fn), set_active=True)
    with MockBridgeServer(port=0, seed=42) as srv:
        env = RealStardewEnv(StarDeepBridgeClient("127.0.0.1", srv.port), scope=ObservationScope.FISHING)
        rt = AgentRuntime(env, skills, FixedGoalStrategy("earn_money_fishing"), SingleSkillTaskPlanner("fishing", 1, 1500))
        try:
            outcomes = rt.run_episode(reset_env=True, seed=42)
        finally:
            env.close()

    summary = {
        "torch_version": torch.__version__,
        "device": str(device),
        "peak_vram_mb": vram_mb,
        "checkpoint_path": str(ckpt_path),
        "loaded_model_id": loaded_meta.model_id,
        "dataset_size": len(ds),
        "losses": losses,
        "heldout_sim_wins_20": wins,
        "agent_runtime_outcome": outcomes[0].__dict__,
    }
    out_report = ROOT / "docs" / "reports" / "ml_smoke_report.json"
    out_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[ML Smoke] DONE:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

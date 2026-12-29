"""End-to-end Phase 0 demonstration (runs completely offline without LLM or game window).

Demonstrates:
1. Real TCP/NDJSON protocol communication against MockBridgeServer.
2. Hot-swapping two implementations of the `fishing` skill (RuleBasedFishing vs PDFishing)
   without modifying AgentRuntime or SingleSkillTaskPlanner.
3. Trajectory recording & replay analysis to JSONL.
4. All 4 decoupled expert strategies on FarmMacroSimulator + demo dataset generation.
5. RuleBasedWorldModel prediction, ranking, and calibration.
6. MemorySystem SQLite persistence & retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stardeep.agent import AgentRuntime, FixedGoalStrategy, SingleSkillTaskPlanner
from stardeep.client import StarDeepBridgeClient
from stardeep.client.mock_server import MockBridgeServer
from stardeep.env import RealStardewEnv
from stardeep.experts import ALL_STRATEGIES, generate_demonstration_trajectory
from stardeep.memory import EpisodeRecord, MemorySystem
from stardeep.protocol import ObservationScope
from stardeep.recording import TrajectoryHeader, TrajectoryRecorder, analyze_trajectory
from stardeep.skills import create_default_registry
from stardeep.world_model import RuleBasedWorldModel


def main() -> None:
    traj_dir = ROOT / "data" / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    db_path = ROOT / "data" / "experiments" / "demo_memory.db"
    mem = MemorySystem(db_path=db_path)

    print("=== 1. Fishing Skill Hot-Swap over TCP/NDJSON ===")
    with MockBridgeServer(port=0, seed=42) as srv:
        skills = create_default_registry()
        planner = SingleSkillTaskPlanner(skill_name="fishing", target_runs=1, max_ticks=1500)
        strategy = FixedGoalStrategy("earn_money_fishing")

        for impl_name in ("RuleBasedFishing", "PDFishing"):
            skills.select_active("fishing", impl_name)
            out_path = traj_dir / f"fishing_{impl_name}.jsonl"
            header = TrajectoryHeader(
                env_name="MockBridgeServer_TCP",
                policy_name=impl_name,
                trajectory_source="rule",
                seed=42,
            )
            client = StarDeepBridgeClient(host="127.0.0.1", port=srv.port)
            recorder = TrajectoryRecorder(out_path, header=header)
            env = RealStardewEnv(client, scope=ObservationScope.FISHING, recorder=recorder)
            runtime = AgentRuntime(env=env, skills=skills, strategy=strategy, planner=planner)
            try:
                outcomes = runtime.run_episode(reset_env=True, seed=42)
            finally:
                env.close()
            summary = analyze_trajectory(out_path)
            print(json.dumps({"impl": impl_name, "outcome": outcomes[0].__dict__, "trajectory": summary}, ensure_ascii=False))
            mem.record_episode(
                EpisodeRecord(
                    summary=f"Fishing trial with {impl_name}: succeeded={outcomes[0].succeeded}, ticks={outcomes[0].ticks_elapsed}",
                    tags=["fishing", impl_name],
                    outcome="ok" if outcomes[0].succeeded else "failed",
                    reward=outcomes[0].cumulative_reward,
                    tick=outcomes[0].ticks_elapsed,
                )
            )

    print("\n=== 2. Expert Strategies & Macro Demo Generation (14 days) ===")
    for name, strat in ALL_STRATEGIES.items():
        out_path = traj_dir / f"expert_{name}_14d.jsonl"
        report = generate_demonstration_trajectory(strat, out_path, days=14, seed=42)
        print(json.dumps(report, ensure_ascii=False))

    print("\n=== 3. World Model Candidate Ranking & Calibration ===")
    wm = RuleBasedWorldModel()
    sample_state = {"money": 500, "stamina": 270.0, "season": "spring", "fishing_level": 2}
    candidates = [
        {"action_type": "buy_seeds", "params": {"crop": "Potato", "quantity": 8}},
        {"action_type": "fish_day_block", "params": {"stamina": 150}},
        {"action_type": "mine_day_block", "params": {"stamina": 150}},
    ]
    ranked = wm.rank_candidates(sample_state, candidates, horizon_days=10)
    for cand, pred in ranked:
        print(f"  {cand['action_type']}: net_ev={pred.expected_net_gain:.1f}, rev={pred.expected_revenue:.1f}, cost={pred.expected_cost:.1f}, unc={pred.uncertainty:.1f}")
    cal = wm.calibrate([
        {"state": sample_state, "action": {"action_type": "fish_day_block", "params": {"stamina": 150}}, "actual_revenue": 1120.0},
    ])
    print("  calibration:", cal)

    print("\n=== 4. Memory Retrieval Check ===")
    hits = mem.retrieve(tag="PDFishing", limit=3)
    print(f"  Retrieved {len(hits)} record(s): {hits[0]['summary'] if hits else 'none'}")
    mem.close()


if __name__ == "__main__":
    main()

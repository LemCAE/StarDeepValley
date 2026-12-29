"""Tests for AgentRuntime, swappable skill implementations, and trajectory record/replay."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from stardeep.agent import AgentRuntime, FixedGoalStrategy, SingleSkillTaskPlanner
from stardeep.client import StarDeepBridgeClient
from stardeep.client.mock_server import MockBridgeServer
from stardeep.env import RealStardewEnv
from stardeep.protocol import ObservationScope
from stardeep.recording import TrajectoryHeader, TrajectoryReader, TrajectoryRecorder, analyze_trajectory
from stardeep.skills import create_default_registry


class TestSkillsAndRuntime(unittest.TestCase):
    def test_hot_swap_fishing_skill_without_changing_upper_layers(self) -> None:
        skills = create_default_registry()
        planner = SingleSkillTaskPlanner(skill_name="fishing", target_runs=1, max_ticks=1500)
        strategy = FixedGoalStrategy("earn_money_fishing")

        results = {}
        with tempfile.TemporaryDirectory() as tmp:
            with MockBridgeServer(port=0, seed=42) as srv:
                for impl in ("RuleBasedFishing", "PDFishing"):
                    skills.select_active("fishing", impl)
                    out_path = Path(tmp) / f"{impl}.jsonl"
                    client = StarDeepBridgeClient(host="127.0.0.1", port=srv.port)
                    recorder = TrajectoryRecorder(out_path, header=TrajectoryHeader(policy_name=impl, seed=42))
                    env = RealStardewEnv(client, scope=ObservationScope.FISHING, recorder=recorder)
                    rt = AgentRuntime(env=env, skills=skills, strategy=strategy, planner=planner)
                    try:
                        outcomes = rt.run_episode(reset_env=True, seed=42)
                    finally:
                        env.close()

                    self.assertEqual(len(outcomes), 1)
                    self.assertEqual(outcomes[0].impl_name, impl)
                    self.assertGreater(outcomes[0].ticks_elapsed, 0)

                    # Replay & analyze JSONL
                    steps = list(TrajectoryReader(out_path).iter_steps())
                    summary = analyze_trajectory(out_path)
                    self.assertEqual(summary["num_steps"], len(steps))
                    self.assertEqual(summary["policy_name"], impl)
                    results[impl] = outcomes[0]

        self.assertNotEqual(results["RuleBasedFishing"].impl_name, results["PDFishing"].impl_name)
        self.assertTrue(results["PDFishing"].succeeded, f"Expected PDFishing to catch fish, got {results['PDFishing']}")

    def test_learned_stub_raises_clear_error_until_weights_loaded(self) -> None:
        skills = create_default_registry()
        stub = skills.get("fishing", "PPOFishing")
        self.assertEqual(stub.impl_name, "PPOFishing")
        with MockBridgeServer(port=0, seed=1) as srv:
            with StarDeepBridgeClient(host="127.0.0.1", port=srv.port) as client:
                state = client.get_state(ObservationScope.FISHING)
                with self.assertRaises(NotImplementedError):
                    stub.select_action(state)


if __name__ == "__main__":
    unittest.main()

"""Tests for simulators, knowledge, experts, world model, memory, and reward valuation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from stardeep.env import FishingMicroEnv, MacroFarmEnv
from stardeep.experts import ALL_STRATEGIES, generate_demonstration_trajectory
from stardeep.knowledge import KnowledgeBase
from stardeep.memory import EpisodeRecord, MemorySystem
from stardeep.protocol import GameState
from stardeep.protocol.states import CropState, FarmState
from stardeep.recording import analyze_trajectory
from stardeep.reward import AssetValuator, RewardCalculator, RewardWeights
from stardeep.sim import FishingConfig, FishingMicroSimulator, VectorizedFishingSim, validate_against_trajectory
from stardeep.world_model import RuleBasedWorldModel


class TestSimWorldModelMemoryReward(unittest.TestCase):
    def test_fishing_micro_sim_and_vectorized(self) -> None:
        env = FishingMicroEnv(FishingConfig(difficulty=35.0), seed=5)
        state, _ = env.reset(seed=5)
        trace = []
        for i in range(60):
            hold = i % 3 == 0
            trace.append({
                "bobber_bar_pos": state.fishing.bobber_bar_pos,
                "bobber_bar_speed": state.fishing.bobber_bar_speed,
                "hold": hold,
            })
            state, _, term, trunc, _ = env.step(hold)
            if term or trunc:
                break
        val = validate_against_trajectory(trace, FishingConfig(difficulty=35.0))
        self.assertGreater(val["samples"], 10)
        self.assertLess(val["pos_mae"], 0.01)

        vec = VectorizedFishingSim(num_envs=32, seed=9)
        obs = vec.reset()
        self.assertEqual(obs.shape, (32, 4))
        obs2, rew, done, trunc = vec.step(np.ones(32, dtype=np.int32))
        self.assertEqual(obs2.shape, (32, 4))
        self.assertEqual(rew.shape, (32,))

    def test_macro_env_and_expert_strategies(self) -> None:
        env = MacroFarmEnv(seed=42)
        env.reset(seed=42)
        mask = env.get_action_mask()
        self.assertEqual(mask.shape, (8,))
        _, _, _, _, info = env.step(("buy_seeds", {"crop": "Parsnip", "quantity": 5}))
        self.assertTrue(info["ok"])

        with tempfile.TemporaryDirectory() as tmp:
            for name, strat in ALL_STRATEGIES.items():
                out = Path(tmp) / f"{name}.jsonl"
                rep = generate_demonstration_trajectory(strat, out, days=7, seed=42)
                self.assertEqual(rep["days_simulated"], 7)
                self.assertGreater(rep["steps_recorded"], 0)
                summary = analyze_trajectory(out)
                self.assertEqual(summary["trajectory_source"], "expert")

    def test_knowledge_and_world_model(self) -> None:
        kb = KnowledgeBase()
        best = kb.best_crop_by_gpd("spring", max_days_left=10)
        self.assertIsNotNone(best)
        self.assertIn("Parsnip", kb.to_natural_language())

        wm = RuleBasedWorldModel(kb=kb)
        state = {"money": 500, "stamina": 270.0, "season": "spring", "fishing_level": 1}
        ranked = wm.rank_candidates(
            state,
            [
                {"action_type": "buy_seeds", "params": {"crop": "Parsnip", "quantity": 5}},
                {"action_type": "fish_day_block", "params": {"stamina": 120}},
            ],
            horizon_days=5,
        )
        self.assertEqual(len(ranked), 2)
        cal = wm.calibrate([
            {"state": state, "action": {"action_type": "fish_day_block", "params": {"stamina": 120}}, "actual_revenue": 900.0}
        ])
        self.assertEqual(cal["samples"], 1.0)

    def test_memory_persistence_and_retrieve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.db"
            mem = MemorySystem(db_path=db)
            mem.working.put("goal", "buy_strawberries")
            mem.goals.push_goal("g1", "Save 2000g before Spring 13", priority=10)
            mem.record_episode(EpisodeRecord(summary="Caught Sunfish with PDFishing", tags=["fishing", "success"], reward=6.5, tick=300))
            hits = mem.retrieve(query="Sunfish", tag="fishing")
            self.assertEqual(len(hits), 1)
            mem.goals.complete_goal("g1")
            self.assertEqual(len(mem.goals.completed_goals), 1)
            mem.close()

    def test_reward_avoids_double_counting_by_default(self) -> None:
        s0 = GameState(farm=FarmState(crops=[CropState(tile_x=1, tile_y=1, crop_id="24", name="Parsnip", phase=4, ready_to_harvest=True)]))
        s0.player.money = 100
        s1 = GameState(farm=FarmState(crops=[]))
        s1.player.money = 135
        calc = RewardCalculator(RewardWeights())
        reward, comps = calc.compute(s0, s1)
        self.assertAlmostEqual(comps["cash"], 35.0)
        self.assertNotIn("inventory_value", comps)
        assets = AssetValuator().evaluate(s0)
        self.assertAlmostEqual(assets.total_net_worth, 135.0)


if __name__ == "__main__":
    unittest.main()

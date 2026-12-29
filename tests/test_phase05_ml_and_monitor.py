"""Tests for Phase 0.5 ML infrastructure, Gymnasium wrappers, PairedRecordStore, and Monitor APIs."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np

from stardeep.ml import ModelHub, ModelMetadata
from stardeep.ml.gym_compat import GymFishingEnv, GymVectorFishingEnv
from stardeep.monitor import MonitorState, create_monitor_app
from stardeep.sim import FishingConfig
from stardeep.world_model.paired import PairedRecordStore, PairedTransitionRecord


class TestPhase05MLAndMonitor(unittest.TestCase):
    def test_gym_fishing_and_vector_env_shapes(self) -> None:
        env = GymFishingEnv(FishingConfig(difficulty=35.0), seed=1)
        obs, info = env.reset(seed=1)
        self.assertEqual(obs.shape, (6,))
        self.assertEqual(obs.dtype, np.float32)
        obs2, rew, term, trunc, _ = env.step(1)
        self.assertEqual(obs2.shape, (6,))
        self.assertIsInstance(rew, float)

        vec = GymVectorFishingEnv(num_envs=16, seed=2)
        vobs = vec.reset()
        self.assertEqual(vobs.shape, (16, 6))
        vobs2, vrew, vterm, vtrunc = vec.step(np.zeros(16, dtype=np.int32))
        self.assertEqual(vobs2.shape, (16, 6))
        self.assertEqual(vrew.shape, (16,))

    def test_model_hub_checkpoint_roundtrip(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            hub = ModelHub(tmp)
            meta = ModelMetadata(model_id="unit_test_m", skill_name="fishing", arch="Linear", obs_dim=6, action_dim=2)
            state = {"w": torch.ones(2, 6)}
            hub.save_checkpoint(meta, state)
            loaded_meta, ckpt = hub.load_checkpoint("unit_test_m")
            self.assertEqual(loaded_meta.model_id, "unit_test_m")
            self.assertTrue(torch.equal(ckpt["model_state"]["w"], torch.ones(2, 6)))
            self.assertEqual(len(hub.list_models()), 1)

    def test_paired_record_store_error_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PairedRecordStore(Path(tmp) / "paired.jsonl")
            store.append(PairedTransitionRecord(
                task_name="fish_day_block",
                state_before={"money": 500},
                action={"action_type": "fish_day_block"},
                real_outcome={"revenue": 900.0},
                macro_prediction={"expected_revenue": 1000.0},
            ))
            store.append(PairedTransitionRecord(
                task_name="fish_day_block",
                state_before={"money": 900},
                action={"action_type": "fish_day_block"},
                real_outcome={"revenue": 1100.0},
                macro_prediction={"expected_revenue": 1000.0},
            ))
            summary = store.error_summary()
            self.assertEqual(summary["count"], 2.0)
            self.assertAlmostEqual(summary["revenue_mae"], 100.0)
            self.assertAlmostEqual(summary["revenue_bias"], 0.0)

    def test_extended_monitor_endpoints(self) -> None:
        app = create_monitor_app(MonitorState())
        client = TestClient(app)
        self.assertEqual(client.get("/api/models").status_code, 200)
        self.assertEqual(client.get("/api/resources").status_code, 200)
        self.assertEqual(client.get("/api/world_model").status_code, 200)


if __name__ == "__main__":
    unittest.main()

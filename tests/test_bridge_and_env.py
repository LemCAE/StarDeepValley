"""Integration tests for TCP/NDJSON bridge client, run modes, batching, and RealStardewEnv."""

from __future__ import annotations

import unittest

from stardeep.client import BridgeError, StarDeepBridgeClient
from stardeep.client.mock_server import MockBridgeServer
from stardeep.env import RealStardewEnv
from stardeep.protocol import (
    ActionLevel,
    AgentAction,
    MessageType,
    ObservationScope,
    ProtocolRequest,
    RunMode,
)


class TestBridgeAndEnv(unittest.TestCase):
    def test_tcp_handshake_modes_step_pause_resume_and_batch(self) -> None:
        with MockBridgeServer(port=0, seed=7, privileged_channel_enabled=True) as srv:
            with StarDeepBridgeClient(host="127.0.0.1", port=srv.port) as client:
                self.assertTrue(client.heartbeat())
                info = client.bridge_info
                self.assertTrue(info.get("is_mock"))
                self.assertTrue(info.get("save_isolated"))

                # Pause -> Step exact ticks -> Verify tick count
                client.pause()
                s0 = client.get_state(ObservationScope.FISHING)
                self.assertTrue(s0.paused)
                client.step_ticks(5)
                s1 = client.get_state(ObservationScope.FISHING)
                self.assertEqual(s1.tick - s0.tick, 5)
                self.assertNotIn("rng_internal", s1.metadata)

                # Run modes
                client.set_mode(RunMode.FAST_FORWARD, speed_multiplier=4, skip_draw_every_n=0)
                m = client.metrics()
                self.assertEqual(m["mode"], "fast_forward")
                self.assertEqual(m["speed_multiplier"], 4)

                client.resume()
                self.assertFalse(client.get_state(ObservationScope.MINIMAL).paused)

                # Batch
                responses = client.batch([
                    ProtocolRequest(type=MessageType.METRICS),
                    ProtocolRequest(type=MessageType.GET_STATE, payload={"scope": "minimal"}),
                ])
                self.assertEqual(len(responses), 2)
                self.assertTrue(all(r.ok for r in responses))

    def test_privileged_reset_disabled_is_rejected(self) -> None:
        with MockBridgeServer(port=0, privileged_channel_enabled=False) as srv:
            with StarDeepBridgeClient(host="127.0.0.1", port=srv.port) as client:
                with self.assertRaises(BridgeError) as ctx:
                    client.reset()
                self.assertEqual(ctx.exception.code, "PRIVILEGED_DISABLED")

    def test_real_env_lifecycle_and_action_mask(self) -> None:
        with MockBridgeServer(port=0, seed=11) as srv:
            client = StarDeepBridgeClient(host="127.0.0.1", port=srv.port)
            env = RealStardewEnv(client, scope=ObservationScope.FISHING)
            try:
                state, info = env.reset(seed=11)
                self.assertEqual(info["episode_id"], 1)
                mask = env.get_action_mask()
                self.assertEqual(mask.shape, (6,))
                self.assertEqual(mask[5], 1)  # reeling -> hold_reel legal

                action = AgentAction(level=ActionLevel.A0_RAW, action_type="hold_reel", params={"hold": True})
                next_state, reward, term, trunc, step_info = env.step(action)
                self.assertEqual(next_state.tick, state.tick + 1)
                self.assertIsInstance(reward, float)
                self.assertIn("eval_metrics", step_info)
                self.assertFalse(trunc)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()

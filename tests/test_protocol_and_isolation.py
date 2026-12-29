"""Protocol versioning, scope projection, and privileged-info isolation tests."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from stardeep.protocol import (
    PROTOCOL_VERSION,
    ActionLevel,
    AdminCommand,
    AgentAction,
    GameState,
    MessageType,
    ObservationScope,
    ProtocolRequest,
    decode_ndjson,
    encode_ndjson,
    is_compatible,
    sanitize_dict_for_agent,
)


class TestProtocolAndIsolation(unittest.TestCase):
    def test_version_compatibility(self) -> None:
        self.assertTrue(is_compatible(PROTOCOL_VERSION, "0.1.5"))
        self.assertFalse(is_compatible("0.2.0", PROTOCOL_VERSION))
        self.assertFalse(is_compatible("1.1.0", PROTOCOL_VERSION))
        self.assertFalse(is_compatible("invalid", PROTOCOL_VERSION))

    def test_ndjson_roundtrip(self) -> None:
        req = ProtocolRequest(type=MessageType.GET_STATE, payload={"scope": "fishing"})
        raw = encode_ndjson(req)
        self.assertTrue(raw.endswith(b"\n"))
        parsed = ProtocolRequest.model_validate(decode_ndjson(raw))
        self.assertEqual(parsed.request_id, req.request_id)
        self.assertEqual(parsed.type, MessageType.GET_STATE)

    def test_agent_action_blocks_privileged_commands(self) -> None:
        for bad in ("set_money", "give_item", "admin.reset", "cheat.teleport", "reset"):
            with self.assertRaises(ValidationError, msg=f"Should reject {bad}"):
                AgentAction(level=ActionLevel.A0_RAW, action_type=bad)

        ok = AgentAction(level=ActionLevel.A0_RAW, action_type="hold_reel", params={"hold": True})
        self.assertEqual(ok.action_type, "hold_reel")

    def test_admin_command_is_separate(self) -> None:
        cmd = AdminCommand(command_type="reset", params={"scenario": "spring_day1_standard"})
        self.assertEqual(cmd.command_type, "reset")

    def test_scope_projection_and_forbidden_keys_stripped(self) -> None:
        state = GameState(
            metadata={"world_ready": True, "rng_internal": 999, "nested": {"future_events": ["rain"], "safe": 1}}
        )
        minimal = state.project(ObservationScope.MINIMAL)
        self.assertNotIn("rng_internal", minimal.metadata)
        self.assertNotIn("future_events", minimal.metadata["nested"])
        self.assertEqual(minimal.metadata["nested"]["safe"], 1)
        self.assertIsNone(minimal.fishing)
        self.assertIsNone(minimal.farm)

        clean = sanitize_dict_for_agent({"rng_seed": 1, "env_admin": True, "ok": "yes"})
        self.assertEqual(clean, {"ok": "yes"})


if __name__ == "__main__":
    unittest.main()

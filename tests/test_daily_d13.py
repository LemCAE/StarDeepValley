"""D13 regression tests: isolation, strict parsing, events, menu guards, sleep FSM, ledger."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError

from stardeep.protocol import (
    ActionLevel,
    AgentAction,
    GameEvent,
    GameState,
    MenuState,
    PlayerState,
    WorldTimeState,
    parse_wire_state,
)
from stardeep.client.bridge_client import StarDeepBridgeClient
from stardeep.client.transport import Transport
from stardeep.protocol import MessageType, ProtocolRequest, ProtocolResponse, encode_ndjson, decode_ndjson
from stardeep.recording.day_ledger import DayLedger, LedgerConflictError, inventory_multiset, RunJournal
from stardeep.skills.daily import (
    SleepCancelSkill,
    SleepNightSkill,
    game_clock_minutes,
    validate_save_folder_name,
    verify_day_transition,
)


class _ScriptedTransport(Transport):
    def __init__(self, responses: list[ProtocolResponse]) -> None:
        self._responses = list(responses)
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def send_and_receive(self, payload: bytes) -> bytes:
        req = decode_ndjson(payload)
        resp = self._responses.pop(0)
        resp = resp.model_copy(update={"request_id": req["request_id"]})
        return encode_ndjson(resp)


class TestProtocolAndEvents(unittest.TestCase):
    def test_agent_action_rejects_all_admin_names(self) -> None:
        forbidden = (
            "advance_to_next_day",
            "new_game",
            "load_save",
            "snapshot_save",
            "lock_admin",
            "open_bobber_calibration",
            "probe_seed_shop",
            "dump_game_data",
            "set_fishing_hold_override",
            "prepare_farm_trial",
            "set_money",
            "give_item",
            "reset",
            "admin.new_game",
        )
        for name in forbidden:
            with self.assertRaises(ValidationError, msg=f"Must reject {name}"):
                AgentAction(level=ActionLevel.A1_PRIMITIVE, action_type=name)

    def test_parse_wire_state_rejects_missing_critical_fields(self) -> None:
        # Missing money/date/weather on a world_ready frame must NOT silently fill defaults.
        raw = {
            "tick": 10,
            "metadata": {"world_ready": True},
            "player": {"name": "A", "location": "FarmHouse"},
            "time": {"year": 1, "season": "spring"},
            "menu": {},
        }
        with self.assertRaises(ValueError):
            parse_wire_state(raw)

        # Complete wire payload succeeds.
        complete = {
            "tick": 10,
            "run_mode": "step",
            "paused": True,
            "observation_scope": "farming",
            "metadata": {"world_ready": True, "save_stage": "ready"},
            "player": {
                "name": "A",
                "location": "FarmHouse",
                "x": 576.0,
                "y": 576.0,
                "tile_x": 9,
                "tile_y": 9,
                "facing": 2,
                "stamina": 270.0,
                "max_stamina": 270.0,
                "money": 500,
                "can_move": True,
                "is_in_bed": False,
                "passed_out": False,
            },
            "time": {
                "year": 1,
                "season": "spring",
                "day_of_month": 1,
                "days_played": 1,
                "time_of_day": 600,
                "weather": "Sun",
                "tomorrow_weather": "Sun",
            },
            "menu": {"active_menu": None},
            "event": {"in_event": False},
        }
        st = parse_wire_state(complete)
        self.assertEqual(st.player.money, 500)
        self.assertEqual(st.time.day_of_month, 1)

        # Title/unready frame is allowed without world fields.
        unready = {
            "tick": 0,
            "metadata": {"world_ready": False},
            "player": {"name": "", "location": "TitleScreen", "can_move": False},
            "time": {},
            "menu": {"active_menu": "TitleMenu", "is_title_screen": True},
        }
        st_u = parse_wire_state(unready)
        self.assertFalse(st_u.metadata["world_ready"])

    def test_client_event_cursor_never_drops_events_across_calls(self) -> None:
        ev1 = GameEvent(event_id="e1", seq=1, event_type="day_ending", tick=100)
        ev2 = GameEvent(event_id="e2", seq=2, event_type="saving", tick=101)
        ev3 = GameEvent(event_id="e3", seq=3, event_type="saved", tick=102)
        ev4 = GameEvent(event_id="e4", seq=4, event_type="day_started", tick=103)
        transport = _ScriptedTransport([
            ProtocolResponse(request_id="1", payload={"bridge_version": "0.1.0"}),
            ProtocolResponse(request_id="2", payload={"ok": True}, events=[ev1]),
            ProtocolResponse(request_id="3", payload={"tick": 101}, events=[ev2, ev3]),
            ProtocolResponse(request_id="4", payload={"tick": 103}, events=[ev4]),
        ])
        c = StarDeepBridgeClient(transport=transport)
        c.connect()
        cursor = c.event_cursor()
        c.request(ProtocolRequest(type=MessageType.STEP, payload={"ticks": 1}))
        c.request(ProtocolRequest(type=MessageType.GET_STATE, payload={"scope": "farming"}))
        # Even if caller clears legacy recent_events, cursor buffer retains all events.
        c.recent_events.clear()
        c.request(ProtocolRequest(type=MessageType.GET_STATE, payload={"scope": "farming"}))
        got = c.get_events_since(cursor)
        self.assertEqual([e.event_id for e in got], ["e1", "e2", "e3", "e4"])
        # Duplicate seq is not returned twice when advancing cursor.
        self.assertEqual(c.get_events_since(got[-1].seq), [])

    def test_save_folder_name_guard(self) -> None:
        self.assertEqual(validate_save_folder_name("D13dev01_123456"), "D13dev01_123456")
        for bad in ("", "..", "../foo", "a/b", "a\\b", "C:\\Saves\\x", "foo bar", ".hidden"):
            with self.assertRaises(ValueError, msg=f"Must reject {bad}"):
                validate_save_folder_name(bad)

    def test_game_clock_minutes(self) -> None:
        self.assertEqual(game_clock_minutes(600), 360)
        self.assertEqual(game_clock_minutes(1230), 750)
        self.assertEqual(game_clock_minutes(2400), 1440)
        self.assertEqual(game_clock_minutes(2550), 1550)


class TestSleepVerificationAndLedger(unittest.TestCase):
    def test_verify_day_transition(self) -> None:
        before = GameState(
            tick=100,
            player=PlayerState(name="T", location="FarmHouse", money=500, passed_out=False),
            time=WorldTimeState(year=1, season="spring", day_of_month=1, days_played=1, time_of_day=620),
            metadata={"world_ready": True, "save_stage": "ready"},
        )
        after_ok = before.model_copy(
            update={
                "tick": 320,
                "time": WorldTimeState(year=1, season="spring", day_of_month=2, days_played=2, time_of_day=600),
            }
        )
        ok, info = verify_day_transition(
            before,
            after_ok,
            events=[{"event_type": "day_ending"}, {"event_type": "day_started"}, {"event_type": "saved"}],
            had_bed_trigger=True,
            had_confirm=True,
            had_morning_action=True,
        )
        self.assertTrue(ok, info)

        # Jump of 2 days must fail.
        after_jump = after_ok.model_copy(
            update={"time": WorldTimeState(year=1, season="spring", day_of_month=3, days_played=3, time_of_day=600)}
        )
        ok_j, info_j = verify_day_transition(
            before, after_jump, events=[{"event_type": "day_started"}],
            had_bed_trigger=True, had_confirm=True, had_morning_action=True,
        )
        self.assertFalse(ok_j)
        self.assertIn("day_delta", info_j["reasons"])

        # Passed out must fail.
        after_po = after_ok.model_copy(
            update={"player": PlayerState(name="T", location="FarmHouse", money=450, passed_out=True)}
        )
        ok_po, info_po = verify_day_transition(
            before, after_po, events=[{"event_type": "day_ending"}, {"event_type": "day_started"}],
            had_bed_trigger=True, had_confirm=True, had_morning_action=True,
        )
        self.assertFalse(ok_po)
        self.assertIn("passed_out", info_po["reasons"])

        # Missing confirm evidence must fail.
        ok_nc, info_nc = verify_day_transition(
            before, after_ok, events=[{"event_type": "day_ending"}, {"event_type": "day_started"}],
            had_bed_trigger=True, had_confirm=False, had_morning_action=True,
        )
        self.assertFalse(ok_nc)
        self.assertIn("missing_confirm", info_nc["reasons"])

    def test_day_ledger_idempotency_conflict_and_reconciliation(self) -> None:
        ledger = DayLedger(root_id="D14t", branch="main")
        # Duplicate identical event is idempotent.
        e = {
            "event_id": "tx1",
            "day": 1,
            "seq": 1,
            "kind": "shop_buy",
            "cash_delta": -20,
            "items_in": [["(O)472", 0, 1]],
            "items_out": [],
            "evidence_tick": 50,
        }
        self.assertTrue(ledger.record_event(e))
        self.assertFalse(ledger.record_event(e))

        # Conflicting content under same event_id raises.
        bad = dict(e, cash_delta=-40)
        with self.assertRaises(LedgerConflictError):
            ledger.record_event(bad)

        # Two distinct real equal-amount shipping events both count.
        ledger.record_event({
            "event_id": "tx2", "day": 1, "seq": 2, "kind": "ship_in",
            "cash_delta": 0, "items_in": [["(O)24", 0, 1]], "items_out": [],
            "evidence_tick": 60,
        })
        ledger.record_event({
            "event_id": "tx3", "day": 1, "seq": 3, "kind": "ship_in",
            "cash_delta": 0, "items_in": [["(O)24", 0, 1]], "items_out": [],
            "evidence_tick": 61,
        })
        ledger.record_event({
            "event_id": "tx4", "day": 1, "seq": 4, "kind": "shipping_payout",
            "cash_delta": 70, "items_in": [], "items_out": [["(O)24", 0, 2]],
            "evidence_tick": 120,
        })
        rec = ledger.reconcile_day(day=1, cash_morning=500, cash_next_morning=550)
        self.assertEqual(rec["e_d"], 0)
        self.assertEqual(rec["B_d"], 70)
        self.assertEqual(rec["P_d"], 20)
        self.assertEqual(rec["bin_balance"], {})

        # Unexplained cash delta is detected.
        rec_bad = ledger.reconcile_day(day=1, cash_morning=500, cash_next_morning=585)
        self.assertEqual(rec_bad["e_d"], 35)

        # Inventory multiset tracks quality separately.
        inv = [
            {"item_id": "(O)24", "quality": 0, "quantity": 2},
            {"item_id": "(O)24", "quality": 2, "quantity": 1},
            {"item_id": "(O)24", "quality": 0, "quantity": 3},
        ]
        self.assertEqual(
            inventory_multiset(inv),
            {("(O)24", 0): 5, ("(O)24", 2): 1},
        )

    def test_empty_bin_and_manual_override_flags(self) -> None:
        ledger = DayLedger(root_id="D13t", branch="main")
        rec = ledger.reconcile_day(day=1, cash_morning=500, cash_next_morning=500)
        self.assertEqual(rec["e_d"], 0)
        self.assertEqual(rec["B_d"], 0)

        ledger.record_event({
            "event_id": "m1", "day": 2, "seq": 1, "kind": "manual_override",
            "cash_delta": 0, "items_in": [], "items_out": [], "evidence_tick": 200,
        })
        rec2 = ledger.reconcile_day(day=2, cash_morning=500, cash_next_morning=500)
        self.assertTrue(rec2["manual_override"])

    def test_run_journal_atomic_append(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            j = RunJournal(Path(td))
            j.write_manifest({"run_id": "test1", "package": "D13"})
            j.append_action({"action_id": "a1", "ok": True})
            j.append_day({"day": 1, "status": "ok"})
            self.assertEqual(json.loads((Path(td) / "manifest.json").read_text())["run_id"], "test1")
            lines = (Path(td) / "actions.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()

"""D14 regression tests: wet-night vs calendar maturity model, item flow ledger, payout checks."""

from __future__ import annotations

import unittest

from stardeep.recording.day_ledger import DayLedger, inventory_multiset
from stardeep.knowledge.crops import regular_offers


def predict_maturity_day_wet(plant_day: int, growth_nights: int, wet_by_night: dict[int, int]) -> int | None:
    """Earliest morning d such that sum_{t < d} w_it >= growth_nights."""
    acc = 0
    for d in sorted(wet_by_night):
        if d < plant_day:
            continue
        acc += int(bool(wet_by_night[d]))
        if acc >= growth_nights:
            return d + 1
    return None


def predict_maturity_day_calendar(plant_day: int, growth_nights: int) -> int:
    return plant_day + growth_nights


class TestD14ModelsAndLedger(unittest.TestCase):
    def test_parsnip_offer_matches_sdv_1615(self) -> None:
        p = regular_offers()["spring"]["472"]
        self.assertEqual(p.seed_id, "472")
        self.assertEqual(p.growth, 4)
        self.assertEqual(p.sell, 35)
        self.assertEqual(p.price, 20)

    def test_wet_night_rule_handles_missed_watering(self) -> None:
        # Control: watered every night 1,2,3,4 -> matures morning 5
        ctrl = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1}
        self.assertEqual(predict_maturity_day_wet(1, 4, ctrl), 5)
        self.assertEqual(predict_maturity_day_calendar(1, 4), 5)

        # Skip night 1 (dry): wet nights 2,3,4,5 -> matures morning 6 (calendar wrong by 1!)
        skip = {1: 0, 2: 1, 3: 1, 4: 1, 5: 1}
        self.assertEqual(predict_maturity_day_wet(1, 4, skip), 6)
        self.assertEqual(predict_maturity_day_calendar(1, 4), 5)

        # Right-censored: only 3 wet nights observed so far
        censored = {1: 0, 2: 1, 3: 1, 4: 1}
        self.assertIsNone(predict_maturity_day_wet(1, 4, censored))

    def test_d14_multi_batch_shipping_and_quality_ledger(self) -> None:
        ledger = DayLedger(root_id="D14t", branch="main")
        # Day 5: harvest 1 normal (35G) + 1 silver (43G), ship both.
        ledger.record_event({
            "event_id": "d5_ship_0", "day": 5, "seq": 1, "kind": "ship_in",
            "cash_delta": 0, "items_in": [["(O)24", 0, 1]], "items_out": [], "evidence_tick": 1000,
        })
        ledger.record_event({
            "event_id": "d5_ship_1", "day": 5, "seq": 2, "kind": "ship_in",
            "cash_delta": 0, "items_in": [["(O)24", 1, 1]], "items_out": [], "evidence_tick": 1020,
        })
        ledger.record_event({
            "event_id": "d5_pay", "day": 5, "seq": 3, "kind": "shipping_payout",
            "cash_delta": 78, "items_in": [], "items_out": [["(O)24", 0, 1], ["(O)24", 1, 1]], "evidence_tick": 1300,
        })
        r5 = ledger.reconcile_day(day=5, cash_morning=500, cash_next_morning=578)
        self.assertEqual(r5["e_d"], 0)
        self.assertEqual(r5["B_d"], 78)
        self.assertEqual(r5["bin_balance"], {})

        # Day 6: empty bin night -> zero payout, e_d = 0
        r6 = ledger.reconcile_day(day=6, cash_morning=578, cash_next_morning=578)
        self.assertEqual(r6["e_d"], 0)
        self.assertEqual(r6["B_d"], 0)

        # Item multiset tracks distinct qualities
        self.assertEqual(
            inventory_multiset([
                {"item_id": "(O)24", "quality": 0, "quantity": 1},
                {"item_id": "(O)24", "quality": 1, "quantity": 1},
            ]),
            {("(O)24", 0): 1, ("(O)24", 1): 1},
        )


if __name__ == "__main__":
    unittest.main()

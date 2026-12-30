"""W17 unit tests: settlement vs salePrice separation, conservation rules, and support thresholds."""

from __future__ import annotations

import unittest

from stardeep.world_model.w17_macro import (
    CATALOG_SALE_PRICE_DIAGNOSTIC,
    MacroCrop,
    MacroState,
    apply_rule_step,
    compute_beta_stats,
    verified_settlement_unit_g,
)


class TestW17Macro(unittest.TestCase):
    def test_settlement_separated_from_sale_price_diagnostic(self) -> None:
        # R2 Finding 6: Sardine catalog=80 vs actual=40, Herring catalog=60 vs actual=30.
        self.assertEqual(CATALOG_SALE_PRICE_DIAGNOSTIC["(O)131"], 80)
        self.assertEqual(verified_settlement_unit_g("(O)131", 0), 40)
        self.assertEqual(CATALOG_SALE_PRICE_DIAGNOSTIC["(O)147"], 60)
        self.assertEqual(verified_settlement_unit_g("(O)147", 0), 30)
        self.assertEqual(verified_settlement_unit_g("(O)24", 0), 35)
        self.assertEqual(verified_settlement_unit_g("(O)24", 2), 52)
        self.assertIsNone(verified_settlement_unit_g("(O)999", 0))

    def test_boundary_conditions_and_conservation(self) -> None:
        s = MacroState(money=30, day_of_month=2, time_of_day=900, bag_slots_used=12, bag_capacity=12)
        ok, why, _ = apply_rule_step(s, "buy_parsnip_seed", qty=2)
        self.assertFalse(ok)
        self.assertEqual(why, "insufficient_funds")

        s2 = MacroState(money=100, day_of_month=3, time_of_day=900)  # Wednesday closed
        ok, why, _ = apply_rule_step(s2, "buy_parsnip_seed", qty=1)
        self.assertFalse(ok)
        self.assertEqual(why, "shop_closed")

        s3 = MacroState(money=100, day_of_month=2, time_of_day=900, bag_slots_used=12, bag_capacity=12)
        ok, why, _ = apply_rule_step(s3, "buy_parsnip_seed", qty=1)
        self.assertFalse(ok)
        self.assertEqual(why, "inventory_full")

        # Wet-night growth & overnight single payout (no double count!)
        s4 = MacroState(
            money=500,
            day_of_month=1,
            inventory={("(O)131", 0): 1, ("(O)147", 0): 1},
            crops=[MacroCrop("(O)24", wet_nights=3, watered_today=True)],
        )
        ok1, _, c1 = apply_rule_step(s4, "ship_item", item_id="(O)131", quality=0, qty=1)
        ok2, _, c2 = apply_rule_step(s4, "ship_item", item_id="(O)147", quality=0, qty=1)
        self.assertTrue(ok1 and ok2)
        self.assertEqual((c1, c2), (0, 0))
        ok_n, _, payout = apply_rule_step(s4, "overnight", is_rain=False, next_season="spring")
        self.assertTrue(ok_n)
        self.assertEqual(payout, 70)  # 40 + 30 actual, NOT 80 + 60!
        self.assertEqual(s4.money, 570)
        self.assertTrue(s4.crops[0].ready())
        # Second empty night pays 0 (no duplicate payout)
        _, _, payout2 = apply_rule_step(s4, "overnight", is_rain=False, next_season="spring")
        self.assertEqual(payout2, 0)
        # Cross-season death
        apply_rule_step(s4, "overnight", is_rain=False, next_season="summer")
        self.assertTrue(s4.crops[0].dead)

    def test_support_threshold_enforced(self) -> None:
        small = [{"root_id": "r1", "ok": True}] * 10
        st = compute_beta_stats("fish_first_catch", small)
        self.assertFalse(st.support_ok)
        self.assertIsNone(st.beta_success_rate)


if __name__ == "__main__":
    unittest.main()

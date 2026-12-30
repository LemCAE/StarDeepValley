"""D16 unit tests: unified fixed vs rolling schedule generator and safety gates."""

from __future__ import annotations

import unittest

from stardeep.agent.daily_scheduler import WeekGoals, can_attempt_task, generate_day_plan
from stardeep.agent.farm_nav import NavMemory, _tool_for_debris, astar_next_dir_mem
from stardeep.agent.travel import _pick_warp_cluster_and_direction, _single_step_ticks
from stardeep.protocol.states import CropState, FarmState, GameState, ItemStack, MapState, PlayerState, WorldTimeState


class TestD16Scheduler(unittest.TestCase):
    def test_fixed_and_rolling_share_identical_initial_plan(self) -> None:
        s = GameState(
            player=PlayerState(money=500, stamina=270.0),
            time=WorldTimeState(days_played=2, time_of_day=600, weather="Sun", is_raining=False),
            farm=FarmState(crops=[CropState(tile_x=64, tile_y=18, crop_id="24", name="24", watered=False)]),
        )
        g = WeekGoals()
        p1 = generate_day_plan(s, g, shop_open_today=True)
        p2 = generate_day_plan(s, g, shop_open_today=True)
        self.assertEqual(p1, p2)
        self.assertEqual(p1[0].kind, "water")
        self.assertEqual(p1[-1].kind, "return_sleep")
        kinds = [t.kind for t in p1]
        self.assertIn("buy_and_plant", kinds)
        self.assertIn("fish", kinds)

    def test_closed_shop_and_late_clock_safety(self) -> None:
        s = GameState(
            player=PlayerState(money=500, stamina=270.0),
            time=WorldTimeState(days_played=3, time_of_day=1630, weather="Rain", is_raining=True),
            farm=FarmState(crops=[CropState(tile_x=64, tile_y=18, crop_id="24", name="24", watered=False)]),
        )
        p = generate_day_plan(s, WeekGoals(), shop_open_today=False)
        kinds = [t.kind for t in p]
        self.assertNotIn("buy_and_plant", kinds)
        self.assertNotIn("water", kinds)
        fish_task = next(t for t in p if t.kind == "fish")
        self.assertTrue(can_attempt_task(fish_task, s))
        s_late = s.model_copy(update={"time": WorldTimeState(days_played=3, time_of_day=2000)})
        self.assertFalse(can_attempt_task(fish_task, s_late))

    def test_fish_in_bag_triggers_shipping_on_replan(self) -> None:
        s = GameState(
            player=PlayerState(
                money=500,
                stamina=200.0,
                inventory=[ItemStack(slot=0, item_id="(O)131", name="Sardine", category="-4", quantity=1)],
            ),
            time=WorldTimeState(days_played=2, time_of_day=1300, weather="Sun", is_raining=False),
            farm=FarmState(crops=[]),
        )
        p = generate_day_plan(s, WeekGoals(fish_caught=True, bought_and_planted=True), shop_open_today=True)
        self.assertEqual(p[0].kind, "ship")

    def test_warp_cluster_picks_center_and_inward_staging(self) -> None:
        beach_warps = [{"x": 53, "y": 110}, {"x": 54, "y": 110}, {"x": 55, "y": 110}]
        target, staging, out_dir = _pick_warp_cluster_and_direction(beach_warps, px=43, py=105)
        self.assertEqual(target, (54, 110))
        self.assertEqual(staging, (54, 109))
        self.assertEqual(out_dir, 2)  # South

        bus_warps = [{"x": 80, "y": 15}, {"x": 80, "y": 16}, {"x": 80, "y": 17}, {"x": 80, "y": 18}]
        target2, staging2, out_dir2 = _pick_warp_cluster_and_direction(bus_warps, px=64, py=17)
        self.assertEqual(target2, (80, 17))
        self.assertEqual(staging2, (79, 17))
        self.assertEqual(out_dir2, 1)  # East

    def test_full_map_clearance_astar_avoids_wall_edge(self) -> None:
        # 5x5 map: obstacle at (2, 2); right wall at x=4; player at (1, 1) heading to (1, 3)
        # Path hugging x=2 (next to obstacle) has clearance penalty; x=0..1 or left avoids brushing it.
        nav = NavMemory()
        bits = [
            "11110",
            "11110",
            "11010",
            "11110",
            "11110",
        ]
        nav.full_maps["Farm"] = {"width": 5, "height": 5, "bits": "".join(bits), "warps": [], "doors": []}
        s = GameState(
            player=PlayerState(location="Farm", tile_x=1, tile_y=1, money=500, stamina=200.0),
            time=WorldTimeState(days_played=1, time_of_day=600),
            map=MapState(name="Farm", width=2, height=2, origin_x=0, origin_y=0, passable_grid=[[1, 1], [1, 1]]),
        )
        # Goal (1, 3) is OUTSIDE the 2x2 local window, only reachable via full map!
        step = astar_next_dir_mem(s, {(1, 3)}, nav)
        self.assertIsNotNone(step)
        assert step is not None
        # At (3, 1) heading south (dir=2): right (4,1) is wall, left (2,1) is open -> must pick left (3)!
        s_bush = s.model_copy(update={"player": PlayerState(location="Farm", tile_x=3, tile_y=1)})
        self.assertEqual(nav.pick_clear_sidestep(s_bush, blocked_dir=2), 3)
        # At (3, 2) heading south (dir=2): BOTH left (2,2) and right (4,2) are blocked -> retreats north (0)!
        s_alley = s.model_copy(update={"player": PlayerState(location="Farm", tile_x=3, tile_y=2)})
        self.assertEqual(nav.pick_clear_sidestep(s_alley, blocked_dir=2), 0)

    def test_single_step_ticks_prevents_busstop_pingpong(self) -> None:
        # BusStop spawn at (11,23) py=1515 heading south (dir=2) to turn row y=24 (target py=1552): rem=37px -> 7t, NOT 12t!
        t_down = _single_step_ticks(px=704.0, py=1515.0, gx=43, gy=24, direction=2, run_len=1)
        self.assertLessEqual(t_down, 8)
        self.assertGreaterEqual(t_down, 5)
        # Long east corridor (run_len=30, rem=2048px) batches up to 48 ticks.
        t_east = _single_step_ticks(px=704.0, py=1552.0, gx=43, gy=24, direction=1, run_len=30)
        self.assertEqual(t_east, 48)

    def test_debris_tool_id_mapping_twigs_use_axe(self) -> None:
        # R2 Finding 1: (O)294 and (O)295 are Twigs -> Axe, NEVER Pickaxe!
        self.assertEqual(_tool_for_debris("", "(O)294")[0], "axe")
        self.assertEqual(_tool_for_debris("", "(O)295")[0], "axe")
        self.assertEqual(_tool_for_debris("Twig", "(O)294")[0], "axe")
        self.assertEqual(_tool_for_debris("Stone", "(O)343")[0], "pickaxe")
        self.assertEqual(_tool_for_debris("", "(O)450")[0], "pickaxe")
        self.assertEqual(_tool_for_debris("Weeds", "(O)674")[0], "scythe")
        self.assertIsNone(_tool_for_debris("Parsnip", "(O)24")[0])


if __name__ == "__main__":
    unittest.main()

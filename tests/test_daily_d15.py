"""D15 unit tests: dynamic nav memory, natural-farm L2 safety layer, monitor control receipts."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from stardeep.agent.farm_nav import NavMemory, bfs_next_dir_mem, discover_clear_plots
from stardeep.agent.natural_farm import NaturalFarmState, select_next_option
from stardeep.monitor.app import MonitorState, create_monitor_app
from stardeep.protocol.states import (
    CropState,
    FarmState,
    GameState,
    ItemStack,
    MapState,
    PlayerState,
    WorldTimeState,
)


class TestD15AgentAndMonitor(unittest.TestCase):
    def test_blocked_edge_memory_reroutes_bfs(self) -> None:
        m = MapState(
            name="Farm",
            width=4,
            height=4,
            origin_x=0,
            origin_y=0,
            passable_grid=[[1, 1, 1, 1] for _ in range(4)],
        )
        s = GameState(player=PlayerState(location="Farm", tile_x=0, tile_y=0), map=m)
        nav = NavMemory()
        # Unblocked: moves east (1) toward (2, 0).
        self.assertEqual(bfs_next_dir_mem(s, {(2, 0)}, nav)[0], 1)
        # Mark porch-like edge (0,0)->(1,0) blocked: must detour south (2)!
        nav.mark_blocked_edge("Farm", (0, 0), (1, 0))
        self.assertEqual(bfs_next_dir_mem(s, {(2, 0)}, nav)[0], 2)

    def test_discover_clear_plots_avoids_farmhouse_porch(self) -> None:
        m = MapState(
            name="Farm",
            width=12,
            height=12,
            origin_x=58,
            origin_y=14,
            passable_grid=[[1] * 12 for _ in range(12)],
        )
        s = GameState(
            player=PlayerState(location="Farm", tile_x=64, tile_y=17),
            map=m,
            farm=FarmState(farmhouse_entry=(64, 15), shipping_bin_location=(71, 14)),
        )
        plots = discover_clear_plots(s, count=3)
        self.assertEqual(len(plots), 3)
        for tx, ty in plots:
            self.assertFalse(ty <= 17 and abs(tx - 64) <= 1)

    def test_safety_layer_overrides_at_late_clock_and_rain_skips_water(self) -> None:
        mem = NaturalFarmState(gift_claimed=True)
        crop = CropState(tile_x=58, tile_y=21, crop_id="24", name="24", watered=False)
        # Rain day skips watering automatically.
        s_rain = GameState(
            player=PlayerState(location="Farm", stamina=250.0, water_left=40),
            time=WorldTimeState(time_of_day=800, weather="Rain", is_raining=True),
            farm=FarmState(crops=[crop]),
        )
        d_rain = select_next_option(s_rain, mem)
        self.assertEqual(d_rain.option, "return_home_sleep")
        self.assertEqual(d_rain.masked["water_crop"], "raining_auto_watered")

        # Sunny late evening triggers safety layer interruption!
        s_late = GameState(
            player=PlayerState(location="Farm", stamina=250.0, water_left=40),
            time=WorldTimeState(time_of_day=2110, weather="Sun", is_raining=False),
            farm=FarmState(crops=[crop]),
        )
        d_late = select_next_option(s_late, mem)
        self.assertEqual(d_late.original_option, "water_crop")
        self.assertEqual(d_late.option, "return_home_sleep")
        self.assertTrue(d_late.safety_interrupted)

        # Ready crop prioritized before shipping or watering.
        s_harv = GameState(
            player=PlayerState(
                location="Farm", stamina=250.0, water_left=40,
                inventory=[ItemStack(slot=0, item_id="(O)24", name="Parsnip", quantity=1)],
            ),
            time=WorldTimeState(time_of_day=900, weather="Sun", is_raining=False),
            farm=FarmState(crops=[crop.model_copy(update={"ready_to_harvest": True})]),
        )
        self.assertEqual(select_next_option(s_harv, mem).option, "harvest_crop")

    def test_monitor_control_pause_step_stop_takeover(self) -> None:
        hub = MonitorState()
        client = TestClient(create_monitor_app(hub))
        self.assertTrue(client.post("/api/control", json={"command": "pause"}).json()["control_flags"]["paused"])
        self.assertTrue(client.post("/api/control", json={"command": "step_once"}).json()["control_flags"]["step_once"])
        self.assertTrue(client.post("/api/control", json={"command": "manual_on", "payload": {"who": "user"}}).json()["control_flags"]["manual_override"])
        status = client.get("/api/status").json()
        self.assertEqual(len(status["takeover_receipts"]), 1)
        self.assertTrue(client.post("/api/control", json={"command": "manual_off"}).json()["ok"])
        self.assertTrue(client.post("/api/control", json={"command": "resume"}).json()["ok"])
        self.assertTrue(client.post("/api/control", json={"command": "stop"}).json()["control_flags"]["stop"])


if __name__ == "__main__":
    unittest.main()

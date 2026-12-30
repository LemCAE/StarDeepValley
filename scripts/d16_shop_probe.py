"""D16 Branch 1 probe: walk Farm -> BusStop -> Town -> SeedShop, inspect doors/counter/hours."""

from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from daily_live import RUNS, isolated_session
from stardeep.agent.farm_nav import NavMemory, exit_farmhouse_nav
from stardeep.agent.travel import traverse_warp, enter_door, walk_toward_coarse
from stardeep.protocol import ObservationScope
from stardeep.recording.day_ledger import RunJournal


def main() -> None:
    folder = RUNS / "D16shop_probe1"
    if folder.exists():
        raise RuntimeError(f"Already exists: {folder}")
    folder.mkdir(parents=True)
    j = RunJournal(folder)
    nav = NavMemory()
    with isolated_session(folder, farmer_name="D16p", farm_name="D16pLab", local_map_radius=24) as (c, _, _):
        st, ok = exit_farmhouse_nav(c, j, nav, "probe", 1)
        print("Farm:", ok, st.player.location, st.player.tile_x, st.player.tile_y, "clock=", st.time.time_of_day, flush=True)
        # Walk Farm -> BusStop (note: y=17 is completely open straight east to x=80!)
        st, ok = traverse_warp(c, j, nav, "probe", 1, "BusStop")
        print("BusStop:", ok, st.player.location, st.player.tile_x, st.player.tile_y, "clock=", st.time.time_of_day, "warps=", st.map.warps, flush=True)
        st, ok = traverse_warp(c, j, nav, "probe", 1, "Town")
        print("Town:", ok, st.player.location, st.player.tile_x, st.player.tile_y, "clock=", st.time.time_of_day, "doors=", st.map.doors, "warps=", [w for w in st.map.warps if w["target_name"] in ("BusStop", "Beach", "SeedShop")], flush=True)


if __name__ == "__main__":
    main()

"""Offline checks. The model server and game are never launched here."""
import json
from pathlib import Path

import pytest

from stardeep.agent.natural_farm import NaturalFarmState
from stardeep.agent.solo import parse_choice, request_body
from stardeep.protocol.states import CropState, FarmState, GameState


def reply(obj, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": json.dumps(obj)}}]}


def test_only_offered_ids_can_be_selected():
    offers = {"plant": "播种", "return_sleep": "睡觉"}
    body = request_body({"clock": 600}, offers, "guide")
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["task"]["enum"] == list(offers)
    choice = {"task": "plant", "note": "开一格地"}
    assert parse_choice(reply(choice), offers).task == "plant"
    for invalid in (choice | {"task": "ship"}, choice | {"task": "advance_to_next_day"},
                    choice | {"params": {"qty": 99}}, choice | {"note": " "}, {}):
        with pytest.raises(ValueError):
            parse_choice(reply(invalid), offers)
    with pytest.raises(ValueError):
        parse_choice(reply(choice, "length"), offers)
    with pytest.raises(ValueError):
        request_body({}, {}, "")


def test_live_offers_and_failure_bounds(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from solo_live import candidates, snapshot

    mem = NaturalFarmState()
    state = GameState(farm=FarmState(crops=[CropState(tile_x=1, tile_y=2, crop_id="24", name="24")]))
    state.player.water_left = 10
    state.player.stamina = 200
    state.time.time_of_day = 610
    obs, dry = snapshot(state, mem)
    assert dry == [(1, 2)]
    assert set(candidates(obs, mem)) == {"water", "return_sleep"}
    state.time.is_raining = True
    assert not snapshot(state, mem)[1]
    assert set(candidates(obs | {"energy": 19}, mem)) == {"return_sleep"}
    assert set(candidates(obs | {"clock": 2100}, mem)) == {"return_sleep"}
    mem.record_failure("water")
    mem.record_failure("water")
    assert set(candidates(obs, mem)) == {"return_sleep"}


def test_spring_continues_after_four_plots_and_has_rainy_day_options(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from solo_live import candidates

    mem = NaturalFarmState()
    obs = dict(clock=620, energy=230, gift=None, planted=4, seeds=11, dry=0, water_left=36,
               yard_checked=False, spring_day=1, trip_today=False, free_slots=3, rod=False)
    assert set(candidates(obs, mem, spring=True)) == {"clear", "plant", "return_sleep"}
    assert set(candidates(obs, mem)) == {"return_sleep"}
    obs.update(spring_day=3, seeds=0, planted=15, rain=True)
    assert set(candidates(obs, mem, spring=True)) == {"clear", "fish", "return_sleep"}
    assert "fish" not in candidates(obs | {"free_slots": 1}, mem, spring=True)
    assert "fish" not in candidates(obs | {"clock": 1840}, mem, spring=True)
    assert "water" not in candidates(obs, mem, spring=True)


def test_debris_tool_selection_and_crop_safety():
    from stardeep.agent.farm_nav import (
        NavMemory, _find_tool_slot, clear_blocking_debris_ahead, count_front_yard_debris,
    )
    from stardeep.protocol.states import InteractableObject, ItemStack, MapState

    state = GameState(
        farm=FarmState(
            farmhouse_entry=(64, 15),
            crops=[CropState(tile_x=64, tile_y=18, crop_id="24", name="24")],
        ),
        map=MapState(
            name="Farm",
            width=10,
            height=10,
            origin_x=60,
            origin_y=15,
            interactables=[
                InteractableObject(tile_x=64, tile_y=18, object_id="(O)674", name="Weeds", kind="object"),
                InteractableObject(tile_x=65, tile_y=18, object_id="(O)675", name="Weeds", kind="object"),
                InteractableObject(tile_x=66, tile_y=19, object_id="(O)343", name="Stone", kind="object"),
            ],
        ),
    )
    state.player.location = "Farm"
    state.player.tile_x, state.player.tile_y = 64, 17
    state.player.stamina = 200.0
    state.player.inventory = [
        ItemStack(slot=0, item_id="(T)Pickaxe", name="Pickaxe", is_tool=True),
        ItemStack(slot=1, item_id="(T)Axe", name="Axe", is_tool=True),
    ]
    assert _find_tool_slot(state, "axe") == 1
    assert _find_tool_slot(state, "pickaxe") == 0
    assert count_front_yard_debris(state, extended=True) == 2

    # Facing crop tile (64, 18) must refuse to swing even if an object shares the coordinate.
    _, did = clear_blocking_debris_ahead(None, None, NavMemory(), "r", "ep", 1, state, 2)
    assert did is False

    state.player.location = "FarmHouse"
    assert count_front_yard_debris(state, extended=True) is None


def test_c01b_offers_and_control_classification(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from solo_live import candidates, classify_offers

    mem = NaturalFarmState()
    obs = dict(
        spring_day=2, clock=700, energy=240, cash=100, rain=False, gift=None,
        planted=15, seeds=0, dry=0, water_left=25, ripe=0,
        bag_free_slots=5, open_plot_tiles=10, yard_debris=6, yard_clears_today=0,
        shippable_items={"fish": 1}, shop_open_today=True, shop_trip_today=False,
        trip_today=False, rod=False,
    )
    offers = candidates(obs, mem, spring=True)
    assert {"clear", "ship", "fish", "buy_1", "buy_2", "buy_4", "return_sleep"} == set(offers)
    assert classify_offers(offers) == "multi_work"
    assert classify_offers({"return_sleep": "sleep"}) == "single_option"
    assert classify_offers({"fish": "fish", "return_sleep": "sleep"}) == "work_or_sleep"

    # Wednesday shop closed & rainy day -> no buy_*, no water
    wed_rain = obs | dict(spring_day=3, rain=True, dry=5, shop_open_today=False, shippable_items={})
    wed_offers = candidates(wed_rain, mem, spring=True)
    assert "buy_1" not in wed_offers and "buy_2" not in wed_offers and "buy_4" not in wed_offers
    assert "water" not in wed_offers and "ship" not in wed_offers
    assert "fish" in wed_offers and "clear" in wed_offers

    # Insufficient cash gates buy_4 while allowing buy_1/buy_2
    poor_offers = candidates(obs | dict(cash=50), mem, spring=True)
    assert "buy_1" in poor_offers and "buy_2" in poor_offers and "buy_4" not in poor_offers


def test_choose_local_with_retry_bounds(monkeypatch):
    from stardeep.agent import solo

    calls = []

    def fake_choose(obs, offers, tutorial, *, port, timeout=20):
        calls.append((port, timeout))
        if len(calls) == 1:
            raise TimeoutError("slow")
        return {"choice": {"task": "return_sleep", "note": "休息"}}

    monkeypatch.setattr(solo, "choose_local", fake_choose)
    out = solo.choose_local_with_retry({}, {"return_sleep": "睡"}, "g", port=17863, retries=1)
    assert out["attempts"] == 2 and len(calls) == 2

    def always_timeout(obs, offers, tutorial, *, port, timeout=20):
        raise TimeoutError("timeout")

    monkeypatch.setattr(solo, "choose_local", always_timeout)
    with pytest.raises(TimeoutError):
        solo.choose_local_with_retry({}, {"return_sleep": "睡"}, "g", port=17863, retries=1)
    with pytest.raises(ValueError):
        solo.choose_local_with_retry({}, {"return_sleep": "睡"}, "g", port=17863, retries=2)


def test_discover_clear_plots_forms_neat_front_yard_block():
    from stardeep.agent.farm_nav import discover_clear_plots
    from stardeep.protocol.states import InteractableObject, MapState

    # Leave y=19 passable as south stance lane for (62,18), (63,18), (64,18),
    # block the rest of the core 5x3, and keep y=36 wide open far away.
    m = MapState(
        name="Farm",
        width=35,
        height=30,
        origin_x=45,
        origin_y=12,
        passable_grid=[[1] * 35 for _ in range(30)],
        interactables=[
            InteractableObject(tile_x=x, tile_y=y, object_id="(O)343", name="Stone", kind="object")
            for y in range(18, 21) for x in range(62, 67)
            if (y == 18 and x in (65, 66)) or y == 20
        ],
    )
    state = GameState(farm=FarmState(farmhouse_entry=(64, 15), shipping_bin_location=(71, 14)), map=m)
    state.player.location = "Farm"
    state.player.tile_x, state.player.tile_y = 64, 17
    plots = discover_clear_plots(state, count=5)
    assert plots == [(62, 18), (63, 18), (64, 18)]


def test_bed_approach_aligns_row_before_bed():
    from stardeep.protocol.states import MapState
    from stardeep.skills.daily import _bed_approach_step

    m = MapState(
        name="FarmHouse",
        width=14,
        height=14,
        origin_x=0,
        origin_y=0,
        passable_grid=[[1] * 14 for _ in range(14)],
        bed_spot=(9, 9),
        bed_tiles=[(9, 9), (10, 9)],
    )
    state = GameState(map=m)
    state.player.location = "FarmHouse"
    state.player.tile_x, state.player.tile_y = 3, 11
    state.player.x, state.player.y = 192.0, 704.0
    # Must walk UP (dir=0) onto row y=9 before walking right, avoiding footboard rubbing on y=10.
    step = _bed_approach_step(state, {(9, 9), (10, 9)}, entering=True)
    assert step is not None and step[0] == 0

    # If a table blocks row y=9 between player and bed, must NOT oscillate back UP onto y=9.
    m.passable_grid[9][6] = 0
    state.player.tile_x, state.player.tile_y = 5, 10
    step_blocked = _bed_approach_step(state, {(9, 9), (10, 9)}, entering=True)
    assert step_blocked is not None and step_blocked[0] == 1


def test_openai_compat_requires_explicit_authorization():
    from stardeep.agent.solo import OpenAICompatConfig, choose_openai_compat

    cfg = OpenAICompatConfig(base_url="https://api.example.com/v1", model="test-model")
    with pytest.raises(PermissionError):
        choose_openai_compat({}, {"return_sleep": "睡"}, "g", config=cfg)

    cfg_auth_no_key = OpenAICompatConfig(
        base_url="https://api.example.com/v1", model="test-model",
        api_key_env="STARDEEP_NONEXISTENT_KEY_TEST", authorized=True,
    )
    with pytest.raises(PermissionError):
        choose_openai_compat({}, {"return_sleep": "睡"}, "g", config=cfg_auth_no_key)


def test_c01c_repeatable_fishing_and_forage_refill(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from solo_live import candidates

    mem = NaturalFarmState()
    obs = dict(
        spring_day=3, clock=1100, hours_left=11.0, energy=200, cash=500, rain=True, gift=None,
        planted=15, seeds=0, dry=0, water_left=8, ripe=0,
        bag_free_slots=4, open_plot_tiles=10, yard_debris=0, yard_clears_today=0,
        forage_visible=2, can_refill_visible=True,
        shippable_items={}, shop_open_today=False, shop_trip_today=False,
        fish_trips_today=1, rod=True,
    )
    offers = candidates(obs, mem, spring=True)
    assert "fish" in offers and "forage" in offers and "refill_can" in offers
    assert "water" not in offers and "buy_1" not in offers
    # No arbitrary daily trip cap: still offered at 3 trips while time/stamina/bag allow.
    assert "fish" in candidates(obs | {"fish_trips_today": 3}, mem, spring=True)
    assert "fish" not in candidates(obs | {"fish_trips_today": 3, "clock": 1840}, mem, spring=True)

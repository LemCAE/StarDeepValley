"""K00–K02. Data contracts that do not require local live sessions."""
import numpy as np
import pytest
import torch

from stardeep.knowledge.crops import regular_offers, regular_shop_day
from stardeep.ml.crop_choice import CropEncoder, Situation, MODES, scorer
from stardeep.sim import FarmMacroSimulator
from stardeep.sim.crop_plan import execute_batch


def test_seed_sources_and_shop_days():
    stock = regular_offers()
    assert [len(stock[s]) for s in ("spring","summer","fall","winter")] == [7,11,11,0]
    assert stock["fall"]["431"].price == 200
    assert "745" not in stock["spring"] and "476" not in stock["spring"]
    assert not regular_shop_day("spring",13) and not regular_shop_day("fall",10)
    assert regular_shop_day("spring",1)


def test_harvest_boundaries_and_minimum_yields():
    stock = regular_offers()
    parsnip = stock["spring"]["472"]
    assert execute_batch(parsnip,24,60,5) == (45,[28])
    assert execute_batch(parsnip,25,60,5) == (-60,[])
    berries = stock["summer"]["481"]
    assert execute_batch(berries,1,80,4) == (520,[14,18,22,26])
    with pytest.raises(ValueError):
        execute_batch(berries,1,79,4)
    for season in stock.values():
        for crop in season.values():
            for day in range(1,29):
                net, dates = execute_batch(crop,day,580,15)
                assert len(dates)==crop.harvests(day)
                assert net==crop.unit_profit(day)*min(580//crop.price,15)


def test_agrees_with_macro_on_shared_spring_crop():
    farm = FarmMacroSimulator(seed=10)
    farm.reset(initial_money=500)
    for act,args in (("buy_seeds",{"crop":"Kale","quantity":4}),("plant_all",{"crop":"Kale"})):
        assert farm.step_action(act,args)[-1]["ok"]
    for _ in range(6):
        farm.step_action("water_all")
        farm.step_action("next_day")
    farm.step_action("harvest_all")
    farm.step_action("sell_all")
    assert farm.state.money-500==execute_batch(regular_offers()["spring"]["477"],1,500,4)[0]


def test_encoder_hides_ablated_features_and_preserves_poor_choices():
    stock = regular_offers()["spring"]
    encoder = CropEncoder(["472"])
    offers = (stock["472"],stock["474"])
    s = Situation("spring",27,40,1,offers)
    x,legal = encoder.encode(s)
    assert legal.tolist()==[True,True,False]
    assert x[1,14]<0 and x[1,15]==1 and x[2,15]==0
    assert not encoder.ablate(x,"identity")[:,9:15].any()
    assert not encoder.ablate(x,"facts")[:,13:15].any()
    assert not encoder.ablate(x,"harvests")[:,14].any()
    assert not encoder.ablate(x,"margin_no_id")[:,15:].any()
    net = scorer(len(encoder.names))
    for mode in MODES:
        a = torch.from_numpy(encoder.ablate(x,mode))
        torch.testing.assert_close(net(a)[[0,2,1]],net(a[[0,2,1]]))

from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pytest

from stardeep.world_model.watering import CareProcess


@pytest.mark.parametrize("days", [0,1,2,7])
def test_distribution_by_path_enumeration(days):
    model = CareProcess(.6,.19,.91)
    exact = np.zeros(days+1)
    for path in product((0,1), repeat=days):
        mass = 1.
        p = model.first
        for w in path:
            mass *= p if w else 1-p
            p = model.after_wet if w else model.after_dry
        exact[sum(path)] += mass
    np.testing.assert_allclose(model.distribution(days),exact)


def test_stationarity_and_dependence():
    p = .75
    k = np.arange(28)
    iid = CareProcess.stationary(p,0).distribution(27)
    persistent = CareProcess.stationary(p,.75).distribution(27)
    np.testing.assert_allclose(iid,[comb(27,i)*p**i*(1-p)**(27-i) for i in k])
    assert persistent.sum() == pytest.approx(1.)
    assert persistent@k == pytest.approx(p*27)
    assert persistent@(k**2) > iid@(k**2)
    model = CareProcess.stationary(p,.75)
    rng = np.random.default_rng(3)
    paths = np.array([model.sample(27,rng) for _ in range(6000)])
    counts = np.bincount(paths.sum(1),minlength=28)
    np.testing.assert_allclose(counts/len(paths),persistent,atol=.015)


def test_fit_ignores_boundaries():
    assert CareProcess.fit([[0,1,1],[1,0,0],[],[0]]) == CareProcess(1/3,.5,.5)
    with pytest.raises(ValueError):
        CareProcess.fit([[0,1],[0,1]])


def test_decision_cannot_see_outcomes_or_select_missing_offers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from watering_risk import encode, evaluate, network, price

    r = dict(day=24, p=.9, rho=0., season="spring", ids=["472","474"], cash=60, plots=5)
    data = encode([dict(r,path=[0]*4),dict(r,path=[1]*4),dict(r,day=28,ids=["472"])])
    np.testing.assert_array_equal(data["x"][0],data["x"][1])
    for mode in ("direct","count"):
        scores,pmf = evaluate(network(mode),mode,data)
        np.testing.assert_array_equal(scores[0],scores[1])
        assert np.all(np.isneginf(scores[:,1]))
        assert (scores[:,2]==0).all()
        if mode=="count":
            assert not pmf[0,5:].any() and pmf[2,0]==1
    # With only four nights left, parsnip earns revenue iff all four nights are wet.
    dist = np.zeros((3,28))
    dist[:2,:5] = CareProcess.stationary(.9,0).distribution(4)
    dist[2,0] = 1
    scores = price(data,dist)
    assert scores[0,0]==pytest.approx(3*(35*.9**4-20))
    assert scores.argmax(1).tolist()==[0,0,2]

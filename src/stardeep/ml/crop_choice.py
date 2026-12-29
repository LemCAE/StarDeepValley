"""Shared candidate scoring, with explicit ablations of factual and computed inputs."""
from dataclasses import dataclass

import numpy as np
from torch import nn

from stardeep.knowledge.crops import SeedOffer

MODES = ("identity", "facts", "harvests", "margin", "facts_no_id", "margin_no_id")
BASE = ("hold", "days_left", "cash", "plots", "price", "quantity", "spring", "summer", "fall")
EXTRA = ("sell_price", "minimum", "growth", "regrow", "harvests", "unit_profit")


@dataclass(frozen=True)
class Situation:
    season: str
    day: int
    cash: int
    plots: int
    offers: tuple[SeedOffer, ...]


class CropEncoder:
    """Encode each offer and a hold-cash option. Unknown IDs have no trained embedding."""

    def __init__(self, known_ids):
        self.ids = tuple(sorted(known_ids))
        self.names = (*BASE, *EXTRA, *self.ids)

    def encode(self, s: Situation):
        x = np.zeros((1 + len(s.offers), len(self.names)), dtype=np.float32)
        x[0, 0] = 1
        x[:, 1:4] = ((28-s.day)/28, s.cash/2500, s.plots/40)
        x[:, 6 + ("spring","summer","fall").index(s.season)] = 1
        legal = np.ones(len(x), bool)
        for j, offer in enumerate(s.offers, 1):
            qty = offer.quantity(s.cash, s.plots)
            legal[j] = qty > 0
            x[j, 4:6] = offer.price/250, qty/40
            x[j, 9:15] = (offer.sell/320, offer.minimum/3, offer.growth/14,
                          max(0, offer.regrow)/5, offer.harvests(s.day)/20, offer.unit_profit(s.day)/500)
            if offer.seed_id in self.ids:
                x[j, 15 + self.ids.index(offer.seed_id)] = 1
        return x, legal

    def ablate(self, x, mode):
        if mode not in MODES:
            raise ValueError(mode)
        out = x.copy()
        end = {"identity":9, "facts":13, "harvests":14, "margin":15}[mode.removesuffix("_no_id")]
        out[..., end:15] = 0
        if mode.endswith("_no_id"):
            out[..., 15:] = 0
        return out


def scorer(dim):
    return nn.Sequential(nn.Linear(dim,48),nn.ReLU(),nn.Linear(48,48),nn.ReLU(),nn.Linear(48,1))

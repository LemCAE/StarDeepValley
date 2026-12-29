"""First-year regular seed offers. Facts, derived quantities and recommendations stay separate."""
from dataclasses import dataclass
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data/knowledge"
CATALOG = DATA / "sdv_1_6_15_catalog.json"
PRICES = DATA / "seed_shop_1_6_15.json"
FESTIVALS = {"spring": (13,24), "summer": (11,28), "fall": (16,27), "winter": (8,25)}


def regular_shop_day(season, day):
    """Conditional on regular Pierre hours, no key, no special events or bundles."""
    return 1 <= day <= 28 and day % 7 != 3 and day not in FESTIVALS[season]


@dataclass(frozen=True)
class SeedOffer:
    seed_id: str
    name: str
    price: int
    sell: int
    minimum: int
    growth: int
    regrow: int

    def harvests(self, day):
        left = 28 - day - self.growth
        if left < 0:
            return 0
        return 1 + (left // self.regrow if self.regrow > 0 else 0)

    def unit_profit(self, day):
        return self.harvests(day) * self.minimum * self.sell - self.price

    def quantity(self, cash, plots):
        return min(plots, cash // self.price)


def regular_offers():
    catalog = json.loads(CATALOG.read_text(encoding="utf8"))
    shop = json.loads(PRICES.read_text(encoding="utf8"))
    if shop["game"] != "1.6.15" or shop["year"] != 1 or shop["game"] not in catalog["source"]:
        raise ValueError("Expected first-year 1.6.15 price and crop sources")
    crops = {c["seed_id"]: c for c in catalog["crops"]}
    result = {}
    for season, prices in shop["prices"].items():
        result[season] = {}
        for seed, price in prices.items():
            c = crops[seed]
            if season not in c["seasons"] or min(price, c["min_stack"], c["growth_days"]) < 1:
                raise ValueError(f"Invalid offer {season} {seed}")
            result[season][seed] = SeedOffer(seed, c["name"], price, c["sell_price"],
                                             c["min_stack"], c["growth_days"], c["regrow_days"])
    return result

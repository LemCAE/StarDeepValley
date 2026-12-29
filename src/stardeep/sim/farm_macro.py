"""Simplified day/task-scale farm economy Macro Simulator (Phase 0 prototype)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CropSpec:
    name: str
    season: str
    seed_cost: int
    sell_price: int
    growth_days: int
    regrow_days: int = 0
    farming_xp: int = 8


CROP_CATALOG: dict[str, CropSpec] = {
    "Parsnip": CropSpec("Parsnip", "spring", 20, 35, 4, 0, 8),
    "Potato": CropSpec("Potato", "spring", 50, 80, 6, 0, 14),
    "Kale": CropSpec("Kale", "spring", 70, 110, 6, 0, 17),
    "Cauliflower": CropSpec("Cauliflower", "spring", 80, 175, 12, 0, 23),
    "Strawberry": CropSpec("Strawberry", "spring", 100, 120, 8, 4, 18),
    "Blueberry": CropSpec("Blueberry", "summer", 80, 150, 13, 4, 10),
    "Melon": CropSpec("Melon", "summer", 80, 250, 12, 0, 27),
    "Starfruit": CropSpec("Starfruit", "summer", 400, 750, 13, 0, 43),
    "Cranberries": CropSpec("Cranberries", "fall", 240, 150, 7, 5, 19),
    "Pumpkin": CropSpec("Pumpkin", "fall", 100, 320, 13, 0, 31),
}

SEASONS = ("spring", "summer", "fall", "winter")


@dataclass
class PlantedPatch:
    crop_name: str
    days_grown: int = 0
    watered_today: bool = False
    ready: bool = False


@dataclass
class MacroFarmState:
    year: int = 1
    season_idx: int = 0
    day_of_month: int = 1
    days_played: int = 1
    money: int = 500
    stamina: float = 270.0
    max_stamina: float = 270.0
    weather: str = "Sun"
    daily_luck: float = 0.0
    farming_xp: int = 0
    fishing_xp: int = 0
    mining_xp: int = 0
    sprinklers: int = 0
    kegs: int = 0
    seeds: dict[str, int] = field(default_factory=lambda: {"Parsnip": 15})
    inventory: dict[str, int] = field(default_factory=dict)
    crops: list[PlantedPatch] = field(default_factory=list)
    total_revenue: int = 0

    @property
    def season(self) -> str:
        return SEASONS[self.season_idx % 4]

    @property
    def farming_level(self) -> int:
        return min(10, int(np.searchsorted([100, 380, 770, 1300, 2150, 3300, 4800, 6900, 10000, 15000], self.farming_xp)))

    @property
    def fishing_level(self) -> int:
        return min(10, int(np.searchsorted([100, 380, 770, 1300, 2150, 3300, 4800, 6900, 10000, 15000], self.fishing_xp)))

    def snapshot(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "season": self.season,
            "day_of_month": self.day_of_month,
            "days_played": self.days_played,
            "money": self.money,
            "stamina": round(self.stamina, 1),
            "weather": self.weather,
            "daily_luck": round(self.daily_luck, 3),
            "farming_level": self.farming_level,
            "fishing_level": self.fishing_level,
            "planted_crops": len(self.crops),
            "ready_crops": sum(1 for c in self.crops if c.ready),
            "seeds": dict(self.seeds),
            "inventory": dict(self.inventory),
            "sprinklers": self.sprinklers,
            "kegs": self.kegs,
            "total_revenue": self.total_revenue,
        }


class FarmMacroSimulator:
    """Task/day-level economic & growth simulator for planning, world models, and HRL."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.state = MacroFarmState()

    def reset(self, *, seed: int | None = None, initial_money: int = 500) -> MacroFarmState:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = MacroFarmState(money=initial_money)
        return self.state

    def step_action(self, action_type: str, params: dict[str, Any] | None = None) -> tuple[MacroFarmState, float, bool, dict[str, Any]]:
        """Execute a macro action: buy_seeds, plant_all, water_all, harvest_all, fish_day_block, mine_day_block, sell_all, next_day."""
        p = params or {}
        s = self.state
        prev_money = s.money
        info: dict[str, Any] = {"action": action_type, "ok": True}

        if action_type == "buy_seeds":
            crop = str(p.get("crop", "Parsnip"))
            qty = max(1, int(p.get("quantity", 1)))
            spec = CROP_CATALOG.get(crop)
            if spec is None or spec.season != s.season:
                info["ok"] = False
                info["reason"] = f"Crop '{crop}' not available in {s.season}."
                return s, -0.5, False, info
            cost = spec.seed_cost * qty
            if s.money < cost:
                qty = s.money // spec.seed_cost
                cost = spec.seed_cost * qty
            if qty <= 0:
                info["ok"] = False
                info["reason"] = "Insufficient gold."
                return s, -0.2, False, info
            s.money -= cost
            s.seeds[crop] = s.seeds.get(crop, 0) + qty
            info["bought"] = qty
            info["cost"] = cost

        elif action_type == "plant_all":
            crop = str(p.get("crop", "Parsnip"))
            avail = s.seeds.get(crop, 0)
            spec = CROP_CATALOG.get(crop)
            if spec is None or avail <= 0:
                info["ok"] = False
                info["reason"] = "No seeds to plant."
                return s, -0.1, False, info
            max_plant = int(s.stamina // 2.0)
            n = min(avail, max_plant)
            s.seeds[crop] -= n
            s.stamina -= n * 2.0
            for _ in range(n):
                s.crops.append(PlantedPatch(crop_name=crop))
            info["planted"] = n

        elif action_type == "water_all":
            unwatered = [c for c in s.crops if not c.watered_today and not c.ready]
            if s.weather == "Rain":
                for c in unwatered:
                    c.watered_today = True
                info["watered"] = len(unwatered)
                info["rain_assisted"] = True
            else:
                n = min(len(unwatered), int(s.stamina // 2.0))
                for c in unwatered[:n]:
                    c.watered_today = True
                s.stamina -= n * 2.0
                info["watered"] = n

        elif action_type == "harvest_all":
            harvested = 0
            remaining: list[PlantedPatch] = []
            for patch in s.crops:
                if patch.ready:
                    spec = CROP_CATALOG[patch.crop_name]
                    s.inventory[patch.crop_name] = s.inventory.get(patch.crop_name, 0) + 1
                    s.farming_xp += spec.farming_xp
                    harvested += 1
                    if spec.regrow_days > 0:
                        patch.ready = False
                        patch.days_grown = max(0, spec.growth_days - spec.regrow_days)
                        remaining.append(patch)
                else:
                    remaining.append(patch)
            s.crops = remaining
            info["harvested"] = harvested

        elif action_type == "fish_day_block":
            energy = min(s.stamina, float(p.get("stamina", 120.0)))
            if energy < 20.0:
                info["ok"] = False
                info["reason"] = "Not enough stamina to fish."
                return s, -0.1, False, info
            s.stamina -= energy
            casts = max(1, int(energy // 10.0))
            skill_factor = 1.0 + 0.08 * s.fishing_level
            luck_factor = 1.0 + s.daily_luck * 2.0
            earned = int(np.sum(self.rng.uniform(45.0, 115.0, size=casts)) * skill_factor * luck_factor)
            s.fishing_xp += casts * 12
            s.money += earned
            s.total_revenue += earned
            info["casts"] = casts
            info["earned"] = earned

        elif action_type == "mine_day_block":
            energy = min(s.stamina, float(p.get("stamina", 100.0)))
            if energy < 20.0:
                info["ok"] = False
                info["reason"] = "Not enough stamina to mine."
                return s, -0.1, False, info
            s.stamina -= energy
            ore_qty = int(self.rng.poisson(max(1.0, energy / 15.0)))
            s.inventory["Copper Ore"] = s.inventory.get("Copper Ore", 0) + ore_qty
            s.mining_xp += ore_qty * 8
            info["ore_collected"] = ore_qty

        elif action_type == "sell_all":
            revenue = 0
            for item, qty in list(s.inventory.items()):
                if item in CROP_CATALOG:
                    revenue += CROP_CATALOG[item].sell_price * qty
                elif item == "Copper Ore":
                    revenue += 5 * qty
                del s.inventory[item]
            s.money += revenue
            s.total_revenue += revenue
            info["revenue"] = revenue

        elif action_type == "next_day":
            self._advance_day()
            info["new_day"] = s.days_played
            info["weather"] = s.weather
        else:
            info["ok"] = False
            info["reason"] = f"Unknown macro action '{action_type}'."
            return s, -0.2, False, info

        reward = float(s.money - prev_money)
        done = s.days_played > 112  # Year 1 complete
        return s, reward, done, info

    def _advance_day(self) -> None:
        s = self.state
        # Advance watered crops
        new_crops: list[PlantedPatch] = []
        for patch in s.crops:
            spec = CROP_CATALOG[patch.crop_name]
            if patch.watered_today or s.weather == "Rain":
                patch.days_grown += 1
                if patch.days_grown >= spec.growth_days:
                    patch.ready = True
            patch.watered_today = False
            new_crops.append(patch)

        s.days_played += 1
        s.day_of_month += 1
        if s.day_of_month > 28:
            s.day_of_month = 1
            s.season_idx += 1
            if s.season_idx >= 4:
                s.season_idx = 0
                s.year += 1
            # Remove out-of-season crops
            new_crops = [c for c in new_crops if CROP_CATALOG[c.crop_name].season == s.season]

        s.crops = new_crops
        s.stamina = s.max_stamina
        rain_prob = 0.05 if s.season == "winter" else 0.18
        s.weather = "Rain" if self.rng.random() < rain_prob else "Sun"
        s.daily_luck = float(self.rng.uniform(-0.1, 0.1))

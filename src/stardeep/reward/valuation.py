"""Independent asset valuation, multi-objective reward, and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from stardeep.protocol import GameState

# Reference unit sell prices (partial baseline; full catalog lives in data/knowledge/)
DEFAULT_CROP_EXPECTED_VALUE: dict[str, float] = {
    "Parsnip": 35.0,
    "Potato": 80.0,
    "Cauliflower": 175.0,
    "Kale": 110.0,
    "Strawberry": 120.0,
    "Blueberry": 50.0,
    "Melon": 250.0,
    "Starfruit": 750.0,
    "Cranberries": 75.0,
    "Pumpkin": 320.0,
    "Ancient Fruit": 550.0,
}

DEFAULT_MACHINE_VALUE: dict[str, float] = {
    "Keg": 600.0,
    "Preserves Jar": 400.0,
    "Bee House": 450.0,
    "Cheese Press": 350.0,
    "Mayonnaise Machine": 250.0,
    "Furnace": 150.0,
    "Seed Maker": 500.0,
}


@dataclass
class RewardWeights:
    cash_delta: float = 1.0
    inventory_value_delta: float = 0.0   # 0 by default to prevent double-counting with cash sales
    planted_crop_ev_delta: float = 0.0   # use via potential shaping when enabled
    machine_value_delta: float = 0.0
    skill_xp_delta: float = 0.05
    task_completion: float = 5.0
    energy_penalty: float = -0.01
    time_penalty: float = -0.002
    invalid_action_penalty: float = -0.2
    fishing_progress_delta: float = 1.0
    fish_caught_bonus: float = 2.0
    use_potential_shaping: bool = True
    discount_gamma: float = 0.99


@dataclass
class AssetBreakdown:
    cash: float = 0.0
    inventory_value: float = 0.0
    shipping_bin_value: float = 0.0
    planted_crop_ev: float = 0.0
    machine_value: float = 0.0
    skill_xp_total: float = 0.0

    @property
    def total_net_worth(self) -> float:
        return (
            self.cash
            + self.inventory_value
            + self.shipping_bin_value
            + self.planted_crop_ev
            + self.machine_value
        )


@dataclass
class EvaluationMetrics:
    """Separate evaluation report — never conflate shaped training reward with true performance."""

    net_worth_start: float = 0.0
    net_worth_end: float = 0.0
    realized_cash_gain: float = 0.0
    crops_harvested: int = 0
    fish_caught: int = 0
    tasks_completed: int = 0
    invalid_actions: int = 0
    total_ticks: int = 0
    stamina_spent: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "net_worth_start": round(self.net_worth_start, 2),
            "net_worth_end": round(self.net_worth_end, 2),
            "net_worth_gain": round(self.net_worth_end - self.net_worth_start, 2),
            "realized_cash_gain": round(self.realized_cash_gain, 2),
            "crops_harvested": self.crops_harvested,
            "fish_caught": self.fish_caught,
            "tasks_completed": self.tasks_completed,
            "invalid_actions": self.invalid_actions,
            "total_ticks": self.total_ticks,
            "stamina_spent": round(self.stamina_spent, 2),
            **self.extra,
        }


class AssetValuator:
    """Estimates current liquid and unrealized farm asset values from a GameState."""

    def __init__(
        self,
        crop_values: dict[str, float] | None = None,
        machine_values: dict[str, float] | None = None,
    ) -> None:
        self.crop_values = dict(DEFAULT_CROP_EXPECTED_VALUE if crop_values is None else crop_values)
        self.machine_values = dict(DEFAULT_MACHINE_VALUE if machine_values is None else machine_values)

    def evaluate(self, state: GameState) -> AssetBreakdown:
        inv_val = sum(
            item.sell_price * item.quantity
            for item in state.player.inventory
            if not item.is_tool
        )
        ship_val = float(state.farm.shipping_bin_value) if state.farm else 0.0
        crop_ev = 0.0
        machine_val = 0.0
        if state.farm:
            for crop in state.farm.crops:
                if crop.dead:
                    continue
                base = self.crop_values.get(crop.name, 40.0)
                maturity = 1.0 if crop.ready_to_harvest else min(0.85, 0.25 + 0.15 * crop.phase)
                crop_ev += base * maturity
            for m in state.farm.machines:
                machine_val += self.machine_values.get(m.name, 100.0)
                if m.ready_for_harvest:
                    machine_val += 50.0
        s = state.player.skills
        xp = float(s.farming_xp + s.fishing_xp + s.foraging_xp + s.mining_xp + s.combat_xp)
        return AssetBreakdown(
            cash=float(state.player.money),
            inventory_value=float(inv_val),
            shipping_bin_value=ship_val,
            planted_crop_ev=crop_ev,
            machine_value=machine_val,
            skill_xp_total=xp,
        )


class RewardCalculator:
    """Computes decomposable step rewards with optional potential-based shaping."""

    def __init__(
        self,
        weights: RewardWeights | None = None,
        valuator: AssetValuator | None = None,
    ) -> None:
        self.weights = weights or RewardWeights()
        self.valuator = valuator or AssetValuator()

    def potential(self, state: GameState) -> float:
        assets = self.valuator.evaluate(state)
        phi = 0.0
        if self.weights.planted_crop_ev_delta:
            phi += self.weights.planted_crop_ev_delta * assets.planted_crop_ev
        if state.fishing and state.fishing.active and state.fishing.reeling:
            phi += self.weights.fishing_progress_delta * state.fishing.distance_from_catching
        return phi

    def compute(
        self,
        prev_state: GameState,
        next_state: GameState,
        *,
        action_ok: bool = True,
        events: list[dict[str, Any]] | None = None,
        duration_ticks: int = 1,
        tasks_completed: int = 0,
    ) -> tuple[float, dict[str, float]]:
        w = self.weights
        a0 = self.valuator.evaluate(prev_state)
        a1 = self.valuator.evaluate(next_state)
        events = events or []

        comps: dict[str, float] = {}
        comps["cash"] = w.cash_delta * (a1.cash - a0.cash)
        if w.inventory_value_delta:
            comps["inventory_value"] = w.inventory_value_delta * (a1.inventory_value - a0.inventory_value)
        if w.machine_value_delta:
            comps["machine_value"] = w.machine_value_delta * (a1.machine_value - a0.machine_value)
        comps["skill_xp"] = w.skill_xp_delta * (a1.skill_xp_total - a0.skill_xp_total)
        comps["task_completion"] = w.task_completion * tasks_completed

        stamina_drop = max(0.0, prev_state.player.stamina - next_state.player.stamina)
        comps["energy"] = w.energy_penalty * stamina_drop
        comps["time"] = w.time_penalty * max(0, duration_ticks)
        comps["invalid_action"] = 0.0 if action_ok else w.invalid_action_penalty

        # Potential-based reward shaping prevents double counting unrealized value vs realized cash
        if w.use_potential_shaping:
            gamma_pow = w.discount_gamma ** max(1, duration_ticks)
            comps["shaping"] = gamma_pow * self.potential(next_state) - self.potential(prev_state)
        else:
            if w.planted_crop_ev_delta:
                comps["planted_crop_ev"] = w.planted_crop_ev_delta * (a1.planted_crop_ev - a0.planted_crop_ev)

        caught = sum(1 for e in events if e.get("event_type") == "fish_caught")
        if caught:
            comps["fish_caught"] = w.fish_caught_bonus * caught

        total = float(sum(comps.values()))
        return total, {k: round(v, 5) for k, v in comps.items()}

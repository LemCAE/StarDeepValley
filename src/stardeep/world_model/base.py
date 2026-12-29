"""World Model prediction interface and deterministic rule-based baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from stardeep.knowledge import KnowledgeBase


@dataclass
class WorldPrediction:
    predicted_state: dict[str, Any]
    expected_revenue: float
    expected_cost: float
    stamina_cost: float
    time_cost_days: float
    success_probability: float
    uncertainty: float
    horizon_days: int = 1
    model_name: str = "unknown"
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def expected_net_gain(self) -> float:
        return self.expected_revenue - self.expected_cost


class WorldModel(ABC):
    """Unified prediction interface for rule, statistical, neural, or hybrid world models."""

    name: str = "base_world_model"

    @abstractmethod
    def predict(
        self,
        state: dict[str, Any],
        candidate_action: dict[str, Any],
        horizon_days: int = 1,
    ) -> WorldPrediction: ...

    def rank_candidates(
        self,
        state: dict[str, Any],
        candidates: list[dict[str, Any]],
        horizon_days: int = 1,
    ) -> list[tuple[dict[str, Any], WorldPrediction]]:
        """Score candidate actions (supports future MPC / tree search / DP planners)."""
        scored = [(c, self.predict(state, c, horizon_days=horizon_days)) for c in candidates]
        scored.sort(key=lambda pair: pair[1].expected_net_gain, reverse=True)
        return scored

    def calibrate(self, real_transitions: list[dict[str, Any]]) -> dict[str, float]:
        """Compute prediction error metrics against real trajectories to prevent exploitation."""
        return {"samples": float(len(real_transitions)), "revenue_mae": 0.0}


class RuleBasedWorldModel(WorldModel):
    """Fast deterministic/analytical baseline using the KnowledgeBase."""

    name = "rule_based_wm_v0_1"

    def __init__(self, kb: KnowledgeBase | None = None) -> None:
        self.kb = kb or KnowledgeBase()
        self.bias_correction = 0.0

    def predict(
        self,
        state: dict[str, Any],
        candidate_action: dict[str, Any],
        horizon_days: int = 1,
    ) -> WorldPrediction:
        atype = str(candidate_action.get("action_type", "noop"))
        params = candidate_action.get("params", {}) or {}
        money = float(state.get("money", 0.0))
        stamina = float(state.get("stamina", 270.0))
        season = str(state.get("season", "spring"))
        next_state = dict(state)

        if atype == "buy_seeds":
            crop_name = str(params.get("crop", "Parsnip"))
            qty = max(1, int(params.get("quantity", 1)))
            crops = {c["name"]: c for c in self.kb.crops_for_season(season)}
            spec = crops.get(crop_name)
            if not spec:
                return WorldPrediction(next_state, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, horizon_days, self.name, "Out-of-season crop")
            cost = float(spec["seed_cost"] * qty)
            ok_prob = 1.0 if money >= cost else 0.0
            growth = int(spec["growth_days"])
            ev = float(spec["sell_price"] * qty) if horizon_days >= growth else 0.0
            next_state["money"] = money - cost if ok_prob else money
            return WorldPrediction(
                predicted_state=next_state,
                expected_revenue=ev,
                expected_cost=cost,
                stamina_cost=qty * 4.0,  # till+plant+initial water proxy
                time_cost_days=min(horizon_days, growth),
                success_probability=ok_prob,
                uncertainty=0.05 if ok_prob else 0.0,
                horizon_days=horizon_days,
                model_name=self.name,
                notes=f"{qty}x {crop_name}, growth={growth}d",
            )

        if atype == "fish_day_block":
            e = min(stamina, float(params.get("stamina", 120.0)))
            casts = max(0, int(e // 10.0))
            lvl = float(state.get("fishing_level", 0))
            ev = max(0.0, casts * 75.0 * (1.0 + 0.08 * lvl) + self.bias_correction)
            next_state["money"] = money + ev
            next_state["stamina"] = max(0.0, stamina - e)
            return WorldPrediction(
                predicted_state=next_state,
                expected_revenue=round(ev, 2),
                expected_cost=0.0,
                stamina_cost=e,
                time_cost_days=round(e / 270.0, 2),
                success_probability=0.92 if casts > 0 else 0.0,
                uncertainty=round(0.28 * ev, 2),  # high RNG variance from fish types
                horizon_days=horizon_days,
                model_name=self.name,
                notes=f"Estimated {casts} casts",
            )

        if atype == "mine_day_block":
            e = min(stamina, float(params.get("stamina", 100.0)))
            ore = e / 15.0
            ev = ore * 5.0
            next_state["stamina"] = max(0.0, stamina - e)
            return WorldPrediction(
                predicted_state=next_state,
                expected_revenue=round(ev, 2),
                expected_cost=0.0,
                stamina_cost=e,
                time_cost_days=round(e / 270.0, 2),
                success_probability=0.88,
                uncertainty=round(0.35 * ev, 2),
                horizon_days=horizon_days,
                model_name=self.name,
                notes=f"Expected ~{ore:.1f} copper ore",
            )

        return WorldPrediction(
            predicted_state=next_state,
            expected_revenue=0.0,
            expected_cost=0.0,
            stamina_cost=0.0,
            time_cost_days=float(horizon_days if atype == "next_day" else 0.0),
            success_probability=1.0,
            uncertainty=0.05,
            horizon_days=horizon_days,
            model_name=self.name,
        )

    def calibrate(self, real_transitions: list[dict[str, Any]]) -> dict[str, float]:
        if not real_transitions:
            return {"samples": 0.0, "revenue_mae": 0.0}
        errors = []
        for tr in real_transitions:
            pred = self.predict(tr["state"], tr["action"])
            actual_rev = float(tr.get("actual_revenue", 0.0))
            errors.append(actual_rev - pred.expected_revenue)
        mae = sum(abs(e) for e in errors) / len(errors)
        mean_err = sum(errors) / len(errors)
        # Gentle residual bias update (bounded to avoid overfitting noise)
        self.bias_correction = max(-100.0, min(100.0, self.bias_correction + 0.1 * mean_err))
        return {
            "samples": float(len(errors)),
            "revenue_mae": round(mae, 3),
            "mean_error": round(mean_err, 3),
            "bias_correction": round(self.bias_correction, 3),
        }

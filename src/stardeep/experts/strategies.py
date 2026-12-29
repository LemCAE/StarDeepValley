"""Representative decoupled expert strategies & demonstration trajectory generator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from stardeep.knowledge import KnowledgeBase
from stardeep.recording import TrajectoryHeader, TrajectoryRecorder, TrajectoryStep
from stardeep.sim import FarmMacroSimulator


class ExpertStrategy(ABC):
    """Macro/expert policy decoupled from AgentRuntime core logic."""

    name: str = "base_expert"
    version: str = "0.1.0"

    @abstractmethod
    def choose_action(self, state_snapshot: dict[str, Any], kb: KnowledgeBase) -> tuple[str, dict[str, Any]]: ...


class BasicClearingStrategy(ExpertStrategy):
    """Conservative early-game loop: water, plant starter parsnips, harvest, sell, light fishing."""

    name = "basic_clearing"

    def choose_action(self, s: dict[str, Any], kb: KnowledgeBase) -> tuple[str, dict[str, Any]]:
        if s["ready_crops"] > 0:
            return "harvest_all", {}
        if s["inventory"]:
            return "sell_all", {}
        if s["seeds"].get("Parsnip", 0) > 0 and s["stamina"] >= 20:
            return "plant_all", {"crop": "Parsnip"}
        if s["planted_crops"] > 0 and s["stamina"] >= 20 and s.get("_needs_water", True):
            return "water_all", {}
        if s["stamina"] >= 40:
            return "fish_day_block", {"stamina": min(60.0, s["stamina"] - 20.0)}
        return "next_day", {}


class FarmingEconomyStrategy(ExpertStrategy):
    """Knowledge-guided crop ROI strategy maximizing farm turnover."""

    name = "farming_economy"

    def choose_action(self, s: dict[str, Any], kb: KnowledgeBase) -> tuple[str, dict[str, Any]]:
        if s["ready_crops"] > 0:
            return "harvest_all", {}
        if s["inventory"]:
            return "sell_all", {}
        days_left = max(1, 28 - int(s["day_of_month"]))
        best = kb.best_crop_by_gpd(s["season"], max_days_left=days_left)
        if best and s["seeds"].get(best["name"], 0) > 0 and s["stamina"] >= 10:
            return "plant_all", {"crop": best["name"]}
        if s.get("_needs_water", False) and s["planted_crops"] > 0 and s["stamina"] >= 10:
            return "water_all", {}
        # Wait to buy more seeds once stamina is low, preventing zero-progress loops.
        if best and s["stamina"] >= 10 and s["seeds"].get(best["name"], 0) == 0 and s["money"] >= best["seed_cost"] * 2 and days_left >= best["growth_days"]:
            spend = int(s["money"] * 0.7)
            qty = max(1, spend // best["seed_cost"])
            return "buy_seeds", {"crop": best["name"], "quantity": qty}
        if s["stamina"] >= 40:
            return "fish_day_block", {"stamina": s["stamina"] - 20.0}
        return "next_day", {}


class FishingProfitStrategy(ExpertStrategy):
    """Early-game cash acceleration via focused fishing blocks."""

    name = "fishing_profit"

    def choose_action(self, s: dict[str, Any], kb: KnowledgeBase) -> tuple[str, dict[str, Any]]:
        if s["ready_crops"] > 0:
            return "harvest_all", {}
        if s["inventory"]:
            return "sell_all", {}
        if s["stamina"] >= 30:
            return "fish_day_block", {"stamina": s["stamina"]}
        return "next_day", {}


class BasicMiningStrategy(ExpertStrategy):
    """Balances mining ore blocks on positive luck days with farm upkeep."""

    name = "basic_mining"

    def choose_action(self, s: dict[str, Any], kb: KnowledgeBase) -> tuple[str, dict[str, Any]]:
        if s["ready_crops"] > 0:
            return "harvest_all", {}
        if s["inventory"]:
            return "sell_all", {}
        if s["daily_luck"] >= -0.02 and s["stamina"] >= 40:
            return "mine_day_block", {"stamina": min(140.0, s["stamina"])}
        if s["stamina"] >= 40:
            return "fish_day_block", {"stamina": min(100.0, s["stamina"])}
        return "next_day", {}


ALL_STRATEGIES: dict[str, ExpertStrategy] = {
    "basic_clearing": BasicClearingStrategy(),
    "farming_economy": FarmingEconomyStrategy(),
    "fishing_profit": FishingProfitStrategy(),
    "basic_mining": BasicMiningStrategy(),
}


def generate_demonstration_trajectory(
    strategy: ExpertStrategy,
    output_path: str | Path,
    *,
    days: int = 14,
    seed: int = 42,
    kb: KnowledgeBase | None = None,
) -> dict[str, Any]:
    """Run an expert strategy on FarmMacroSimulator and export a JSONL demonstration dataset."""
    knowledge = kb or KnowledgeBase()
    sim = FarmMacroSimulator(seed=seed)
    sim.reset(seed=seed)

    header = TrajectoryHeader(
        env_name="FarmMacroSimulator",
        env_config={"days": days},
        policy_name=strategy.name,
        policy_version=strategy.version,
        trajectory_source="expert",
        seed=seed,
    )
    steps_recorded = 0
    total_reward = 0.0
    with TrajectoryRecorder(output_path, header=header) as rec:
        while sim.state.days_played <= days:
            snap = sim.state.snapshot()
            snap["_needs_water"] = any(not c.watered_today and not c.ready for c in sim.state.crops)
            action_type, params = strategy.choose_action(snap, knowledge)
            next_state, reward, done, info = sim.step_action(action_type, params)
            total_reward += reward
            steps_recorded += 1
            rec.record(
                TrajectoryStep(
                    episode_id=1,
                    step_index=steps_recorded,
                    tick=sim.state.days_played,
                    duration_ticks=1,
                    state={k: v for k, v in snap.items() if not k.startswith("_")},
                    action={"level": "A3", "action_type": action_type, "params": params},
                    reward=reward,
                    next_state=next_state.snapshot(),
                    terminated=done or sim.state.days_played > days,
                    task_name=action_type,
                    outcome="ok" if info.get("ok") else "failed",
                )
            )
            if done or steps_recorded > days * 12:
                break

    final = sim.state.snapshot()
    return {
        "strategy": strategy.name,
        "output_path": str(output_path),
        "days_simulated": sim.state.days_played - 1,
        "steps_recorded": steps_recorded,
        "final_money": final["money"],
        "total_revenue": final["total_revenue"],
        "total_reward": round(total_reward, 2),
        "farming_level": final["farming_level"],
        "fishing_level": final["fishing_level"],
    }

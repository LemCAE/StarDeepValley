"""W17 calibrated task-level macro model (rules for conservation, Beta/quantile empiricals for outcomes).

R2 invariants:
- NEVER use catalog salePrice() as actual payout! Track catalog_price and actual_settlement_g separately.
- Keep all failed attempts and missing fields explicitly (no silent dropping or zero-imputation).
- D14-D16 historical confirm logs are strictly dev/calibration sources, never W17 confirmation sets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

# Empirically settled normal-quality payouts verified by ShippingMenu.categoryTotals[5] & e_d=0 (D14-D16).
# Note: SDV Object.salePrice() reports raw catalog base*2 for fish (e.g. Sardine 80 vs actual 40, Herring 60 vs 30)!
ACTUAL_SETTLEMENT_G: dict[tuple[str, int], int] = {
    ("(O)24", 0): 35,   # Parsnip normal (D14new01, D15endure01, D16week_new01)
    ("(O)24", 2): 52,   # Parsnip gold   (D14c_5: 35 + 52 = 87 G)
    ("(O)131", 0): 40,  # Sardine normal (D16fish_new02, D16week_new01)
    ("(O)147", 0): 30,  # Herring normal (D16fish_new02, D16week_val03)
    ("(O)129", 0): 30,  # Anchovy normal (D16week_val03, D16week_new01)
}
CATALOG_SALE_PRICE_DIAGNOSTIC: dict[str, int] = {
    "(O)131": 80,  # WARNING: 2x actual settlement! Diagnostic only.
    "(O)147": 60,  # WARNING: 2x actual settlement! Diagnostic only.
    "(O)129": 60,  # Diagnostic only.
    "(O)24": 35,
}
PARSNIP_SEED_PRICE_G = 20  # K00 + D16shop_new02 verified
PARSNIP_GROW_NIGHTS = 4    # D14new01 wet-night rule 32/32 exact


def verified_settlement_unit_g(item_id: str, quality: int = 0) -> int | None:
    """Return empirically verified settlement price in G, or None if uncalibrated."""
    return ACTUAL_SETTLEMENT_G.get((item_id, int(quality)))


@dataclass(frozen=True)
class TaskStats:
    task_kind: str
    n_attempts: int
    n_ok: int
    n_roots: int
    beta_success_rate: float | None  # None when below PROGRAM.md support threshold (n<30 or roots<5)
    raw_success_rate: float
    duration_s_p50: float | None = None
    duration_s_p90: float | None = None
    support_ok: bool = False


def compute_beta_stats(task_kind: str, records: list[dict[str, Any]]) -> TaskStats:
    n = len(records)
    n_ok = sum(1 for r in records if bool(r.get("ok")))
    roots = {str(r.get("root_id", "")) for r in records if r.get("root_id")}
    n_roots = len(roots)
    support_ok = (n >= 30 and n_roots >= 5)
    beta_rate = (n_ok + 1.0) / (n + 2.0) if support_ok else None
    raw_rate = (n_ok / n) if n > 0 else 0.0
    durs = sorted(float(r["wall_s"]) for r in records if r.get("wall_s") is not None)
    p50 = durs[len(durs) // 2] if durs else None
    p90 = durs[min(len(durs) - 1, int(math.ceil(0.9 * len(durs))) - 1)] if durs else None
    return TaskStats(
        task_kind=task_kind,
        n_attempts=n,
        n_ok=n_ok,
        n_roots=n_roots,
        beta_success_rate=round(beta_rate, 4) if beta_rate is not None else None,
        raw_success_rate=round(raw_rate, 4),
        duration_s_p50=round(p50, 2) if p50 is not None else None,
        duration_s_p90=round(p90, 2) if p90 is not None else None,
        support_ok=support_ok,
    )


def brier_score(probs: list[float], outcomes: list[int]) -> float:
    if not probs:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / len(probs)


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


@dataclass
class MacroCrop:
    item_id: str
    wet_nights: int = 0
    watered_today: bool = False
    dead: bool = False

    def ready(self) -> bool:
        return (not self.dead) and self.item_id == "(O)24" and self.wet_nights >= PARSNIP_GROW_NIGHTS


@dataclass
class MacroState:
    season: str = "spring"
    day_of_month: int = 1
    time_of_day: int = 600
    money: int = 500
    stamina: float = 270.0
    bag_slots_used: int = 6
    bag_capacity: int = 12
    inventory: dict[tuple[str, int], int] = field(default_factory=dict)
    shipping_bin: dict[tuple[str, int], int] = field(default_factory=dict)
    crops: list[MacroCrop] = field(default_factory=list)


def apply_rule_step(state: MacroState, action: str, **params: Any) -> tuple[bool, str, int]:
    """Deterministic conservation-checked rule transition (returns ok, reason, cash_delta)."""
    if action == "buy_parsnip_seed":
        qty = int(params.get("qty", 1))
        shop_open = bool(params.get("shop_open", (state.day_of_month % 7) != 3))
        if not shop_open or not (900 <= state.time_of_day < 1700):
            return False, "shop_closed", 0
        cost = qty * PARSNIP_SEED_PRICE_G
        if state.money < cost:
            return False, "insufficient_funds", 0
        key = ("(O)472", 0)
        if key not in state.inventory and state.bag_slots_used >= state.bag_capacity:
            return False, "inventory_full", 0
        if key not in state.inventory:
            state.bag_slots_used += 1
        state.money -= cost
        state.inventory[key] = state.inventory.get(key, 0) + qty
        return True, "bought", -cost

    if action == "ship_item":
        item_id = str(params["item_id"])
        quality = int(params.get("quality", 0))
        qty = int(params.get("qty", 1))
        key = (item_id, quality)
        if state.inventory.get(key, 0) < qty:
            return False, "not_in_inventory", 0
        if state.time_of_day >= 2600:
            return False, "late_clock", 0
        state.inventory[key] -= qty
        if state.inventory[key] == 0:
            del state.inventory[key]
            state.bag_slots_used = max(0, state.bag_slots_used - 1)
        state.shipping_bin[key] = state.shipping_bin.get(key, 0) + qty
        # No immediate cash until overnight settlement!
        return True, "shipped_pending", 0

    if action == "overnight":
        is_rain = bool(params.get("is_rain", False))
        next_season = str(params.get("next_season", state.season))
        payout = 0
        for (iid, q), qty in list(state.shipping_bin.items()):
            unit = verified_settlement_unit_g(iid, q)
            if unit is None:
                return False, f"uncalibrated_settlement:{iid}@q{q}", 0
            payout += unit * qty
        state.shipping_bin.clear()
        state.money += payout
        for c in state.crops:
            if c.dead:
                continue
            if next_season != state.season and c.item_id == "(O)24":
                c.dead = True
            elif c.watered_today or is_rain:
                c.wet_nights += 1
            c.watered_today = False
        state.season = next_season
        state.day_of_month = 1 if next_season != state.season else state.day_of_month + 1
        state.time_of_day = 600
        state.stamina = 270.0
        return True, "next_morning", payout

    return False, f"unknown_action:{action}", 0

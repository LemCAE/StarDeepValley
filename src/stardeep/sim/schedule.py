"""S18 controlled two-day finite SMDP for studying search vs learned residual value."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

from stardeep.knowledge.crops import regular_offers

SPRING = regular_offers()["spring"]
SEEDS_K10 = ("472", "475", "477", "474")
MARGINS_K10 = tuple(float(SPRING[k].unit_profit(1)) for k in SEEDS_K10)
END_DAY_ACTION = -1  # Special action index to end current day immediately


@dataclass(frozen=True)
class Order:
    region: int        # 0, 1, 2 (home is 0)
    margin: float      # K10 unit net value (already net of seed cost)
    deferred: bool     # False=instant (pays day 0/1), True=deferred (pays only if done day 0)


@dataclass(frozen=True)
class ScheduleScenario:
    scenario_id: int
    orders: tuple[Order, ...]
    budget_h: int
    stochastic: bool
    initial_z: int     # 0 or 1
    all_instant: bool = False

    def order_multiset_key(self) -> tuple[tuple[int, float, bool], ...]:
        return tuple(sorted((o.region, o.margin, o.deferred) for o in self.orders))


@dataclass(frozen=True)
class ScheduleState:
    day: int            # 0 or 1 (2 = terminal)
    time_left: int
    energy_left: int
    region: int         # 0, 1, 2
    remaining_mask: int # bitmask of unattempted orders
    z: int              # public congestion flag 0 or 1
    attempt_idx: int    # index into exogenous RNG table for current day


def order_utility(order: Order, alpha: float) -> float:
    return (1.0 - alpha) * 40.0 + alpha * order.margin


def extra_delay_prob(z: int, stochastic: bool) -> float:
    if not stochastic:
        return 0.0
    return 0.1 if z == 0 else 0.5


def legal_actions(state: ScheduleState, n_orders: int) -> list[int]:
    if state.day >= 2:
        return []
    actions: list[int] = [END_DAY_ACTION]
    if state.time_left > 0 and state.energy_left > 0:
        for i in range(n_orders):
            if (state.remaining_mask >> i) & 1:
                actions.append(i)
    return actions


def initial_state(scenario: ScheduleScenario) -> ScheduleState:
    return ScheduleState(
        day=0,
        time_left=scenario.budget_h,
        energy_left=scenario.budget_h,
        region=0,
        remaining_mask=(1 << len(scenario.orders)) - 1,
        z=scenario.initial_z,
        attempt_idx=0,
    )


def _advance_day(state: ScheduleState, next_z: int, budget_h: int) -> ScheduleState:
    next_day = state.day + 1
    if next_day >= 2:
        return ScheduleState(day=2, time_left=0, energy_left=0, region=0, remaining_mask=state.remaining_mask, z=next_z, attempt_idx=0)
    return ScheduleState(
        day=next_day,
        time_left=budget_h,
        energy_left=budget_h,
        region=0,
        remaining_mask=state.remaining_mask,
        z=next_z,
        attempt_idx=0,
    )


def transition_dist(
    scenario: ScheduleScenario,
    state: ScheduleState,
    action: int,
    alpha: float,
) -> list[tuple[float, ScheduleState, float, int | None]]:
    """Exact transition distribution: list of (prob, next_state, reward, payout_day)."""
    if state.day >= 2:
        return []
    if action == END_DAY_ACTION:
        return [(1.0, _advance_day(state, state.z, scenario.budget_h), 0.0, None)]

    order = scenario.orders[action]
    next_mask = state.remaining_mask & ~(1 << action)
    base_cost = 1 + (1 if order.region != state.region else 0)
    p_delay = extra_delay_prob(state.z, scenario.stochastic)
    outcomes: list[tuple[float, ScheduleState, float, int | None]] = []

    delay_branches = [(1.0, 0)] if p_delay == 0.0 else [(1.0 - p_delay, 0), (p_delay, 1)]
    z_branches = [(0.8, state.z), (0.2, 1 - state.z)]

    for p_d, extra in delay_branches:
        cost = base_cost + extra
        exceeded = cost > state.time_left
        if exceeded:
            # Exceeds daily budget: exhaust day, no payout, auto-advance to next day.
            for p_z, nz in z_branches:
                ns = _advance_day(
                    ScheduleState(state.day, 0, 0, state.region, next_mask, state.z, state.attempt_idx + 1),
                    nz,
                    scenario.budget_h,
                )
                outcomes.append((p_d * p_z, ns, 0.0, None))
        else:
            new_t = state.time_left - cost
            new_e = state.energy_left - 1
            on_time = (not order.deferred) or (state.day == 0)
            rew = order_utility(order, alpha) if on_time else 0.0
            pay_day = (state.day + 1 if order.deferred else state.day) if on_time else None
            for p_z, nz in z_branches:
                if new_t == 0 or new_e == 0:
                    ns = _advance_day(
                        ScheduleState(state.day, new_t, new_e, order.region, next_mask, nz, state.attempt_idx + 1),
                        nz,
                        scenario.budget_h,
                    )
                else:
                    ns = ScheduleState(
                        day=state.day,
                        time_left=new_t,
                        energy_left=new_e,
                        region=order.region,
                        remaining_mask=next_mask,
                        z=nz,
                        attempt_idx=state.attempt_idx + 1,
                    )
                outcomes.append((p_d * p_z, ns, rew, pay_day))
    return outcomes


def generate_scenario(
    rng: np.random.Generator,
    scenario_id: int,
    n_orders: int,
    budget_h: int,
    stochastic: bool,
    *,
    all_instant: bool = False,
) -> ScheduleScenario:
    orders = []
    for _ in range(n_orders):
        reg = int(rng.integers(0, 3))
        m = float(MARGINS_K10[int(rng.integers(0, len(MARGINS_K10)))])
        deferred = False if all_instant else bool(rng.integers(0, 2))
        orders.append(Order(region=reg, margin=m, deferred=deferred))
    init_z = int(rng.integers(0, 2))
    return ScheduleScenario(
        scenario_id=scenario_id,
        orders=tuple(orders),
        budget_h=budget_h,
        stochastic=stochastic,
        initial_z=init_z,
        all_instant=all_instant,
    )


def build_exogenous_table(rng: np.random.Generator, max_attempts_per_day: int = 20) -> dict[tuple[int, int], tuple[float, float]]:
    """Fixed (u_delay, u_z_flip) per (day, attempt_idx) shared across paired policies."""
    table: dict[tuple[int, int], tuple[float, float]] = {}
    for d in (0, 1):
        for a in range(max_attempts_per_day):
            table[(d, a)] = (float(rng.random()), float(rng.random()))
    return table


def sample_transition_paired(
    scenario: ScheduleScenario,
    state: ScheduleState,
    action: int,
    alpha: float,
    exo_table: dict[tuple[int, int], tuple[float, float]],
) -> tuple[ScheduleState, float, int | None]:
    if action == END_DAY_ACTION:
        return _advance_day(state, state.z, scenario.budget_h), 0.0, None
    order = scenario.orders[action]
    u_delay, u_z = exo_table[(state.day, state.attempt_idx)]
    next_mask = state.remaining_mask & ~(1 << action)
    base_cost = 1 + (1 if order.region != state.region else 0)
    extra = 1 if (u_delay < extra_delay_prob(state.z, scenario.stochastic)) else 0
    nz = state.z if u_z < 0.8 else (1 - state.z)
    cost = base_cost + extra
    if cost > state.time_left:
        ns = _advance_day(
            ScheduleState(state.day, 0, 0, state.region, next_mask, state.z, state.attempt_idx + 1),
            nz,
            scenario.budget_h,
        )
        return ns, 0.0, None
    new_t = state.time_left - cost
    new_e = state.energy_left - 1
    on_time = (not order.deferred) or (state.day == 0)
    rew = order_utility(order, alpha) if on_time else 0.0
    pay_day = (state.day + 1 if order.deferred else state.day) if on_time else None
    if new_t == 0 or new_e == 0:
        ns = _advance_day(
            ScheduleState(state.day, new_t, new_e, order.region, next_mask, nz, state.attempt_idx + 1),
            nz,
            scenario.budget_h,
        )
    else:
        ns = ScheduleState(state.day, new_t, new_e, order.region, next_mask, nz, state.attempt_idx + 1)
    return ns, rew, pay_day


class ExactDPSolver:
    """Bounded-depth or exact memoized expected-value DP. Each instance has its own cache."""

    def __init__(self, scenario: ScheduleScenario, alpha: float) -> None:
        self.scenario = scenario
        self.alpha = alpha
        self.cache: dict[tuple[int, int, int, int, int, int, int], float] = {}
        self.nodes_expanded = 0
        self.cache_hits = 0

    def _key(self, s: ScheduleState, depth: int) -> tuple[int, int, int, int, int, int, int]:
        return (s.day, s.time_left, s.energy_left, s.region, s.remaining_mask, s.z, depth)

    def value(self, state: ScheduleState, depth: int, *, deadline: float | None = None) -> float:
        if state.day >= 2 or depth <= 0:
            return 0.0
        k = self._key(state, depth)
        if k in self.cache:
            self.cache_hits += 1
            return self.cache[k]
        if deadline is not None and time.perf_counter() > deadline:
            raise TimeoutError("DP deadline exceeded")
        self.nodes_expanded += 1
        best = -math.inf
        for a in legal_actions(state, len(self.scenario.orders)):
            q = self.q_value(state, a, depth, deadline=deadline)
            if q > best:
                best = q
        self.cache[k] = 0.0 if best == -math.inf else best
        return self.cache[k]

    def q_value(self, state: ScheduleState, action: int, depth: int, *, deadline: float | None = None) -> float:
        if state.day >= 2 or depth <= 0:
            return 0.0
        acc = 0.0
        for prob, ns, rew, _ in transition_dist(self.scenario, state, action, self.alpha):
            acc += prob * (rew + self.value(ns, depth - 1, deadline=deadline))
        return acc

    def q_all(self, state: ScheduleState, depth: int, *, deadline: float | None = None) -> dict[int, float]:
        return {a: self.q_value(state, a, depth, deadline=deadline) for a in legal_actions(state, len(self.scenario.orders))}

    def best_action(self, state: ScheduleState, depth: int, *, deadline: float | None = None) -> tuple[int, dict[int, float]]:
        qs = self.q_all(state, depth, deadline=deadline)
        # Fixed deterministic tie-break: higher Q, then END_DAY last? Keep ascending action ID for consistency.
        best_a = max(qs.keys(), key=lambda a: (round(qs[a], 9), -a if a >= 0 else -10**6))
        return best_a, qs


def greedy_action(scenario: ScheduleScenario, state: ScheduleState, alpha: float) -> int:
    """Fast 1-step greedy baseline maximizing expected immediate reward per unit base time."""
    acts = legal_actions(state, len(scenario.orders))
    if not acts:
        return END_DAY_ACTION
    best_a = END_DAY_ACTION
    best_score = 0.0
    for a in acts:
        if a == END_DAY_ACTION:
            continue
        order = scenario.orders[a]
        base_cost = 1 + (1 if order.region != state.region else 0)
        on_time = (not order.deferred) or (state.day == 0)
        if not on_time or base_cost > state.time_left:
            continue
        p_ok = 1.0 - (extra_delay_prob(state.z, scenario.stochastic) if base_cost == state.time_left else 0.0)
        score = (p_ok * order_utility(order, alpha)) / base_cost
        if score > best_score:
            best_score = score
            best_a = a
    return best_a


def iterative_deepening_action(
    scenario: ScheduleScenario,
    state: ScheduleState,
    alpha: float,
    *,
    time_limit_ms: float = 10.0,
    max_depth: int = 8,
) -> tuple[int, int, bool, float, int]:
    """Return (action, completed_depth, timed_out, elapsed_ms, nodes_expanded)."""
    t0 = time.perf_counter()
    deadline = t0 + time_limit_ms / 1000.0
    solver = ExactDPSolver(scenario, alpha)
    best_a = greedy_action(scenario, state, alpha)
    completed = 0
    timed_out = False
    for d in range(1, max_depth + 1):
        try:
            a, _ = solver.best_action(state, d, deadline=deadline)
            best_a = a
            completed = d
        except TimeoutError:
            timed_out = True
            break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_a, completed, timed_out, elapsed_ms, solver.nodes_expanded


def brute_force_value(scenario: ScheduleScenario, state: ScheduleState, alpha: float) -> float:
    """Uncached recursive brute-force expected value for validating ExactDPSolver on n<=4."""
    if state.day >= 2:
        return 0.0
    acts = legal_actions(state, len(scenario.orders))
    if not acts:
        return 0.0
    best = -math.inf
    for a in acts:
        acc = 0.0
        for prob, ns, rew, _ in transition_dist(scenario, state, a, alpha):
            acc += prob * (rew + brute_force_value(scenario, ns, alpha))
        if acc > best:
            best = acc
    return best


def eval_policy_paired(
    scenario: ScheduleScenario,
    alpha: float,
    policy_fn,
    exo_tables: list[dict[tuple[int, int], tuple[float, float]]],
) -> dict[str, Any]:
    totals = []
    steps_list = []
    timeouts = 0
    for tbl in exo_tables:
        s = initial_state(scenario)
        total = 0.0
        steps = 0
        while s.day < 2:
            a, to = policy_fn(scenario, s, alpha)
            timeouts += int(bool(to))
            s, r, _ = sample_transition_paired(scenario, s, a, alpha, tbl)
            total += r
            steps += 1
        totals.append(total)
        steps_list.append(steps)
    return {
        "mean_utility": float(np.mean(totals)),
        "std_utility": float(np.std(totals)),
        "mean_steps": float(np.mean(steps_list)),
        "timeouts": timeouts,
        "totals": totals,
    }

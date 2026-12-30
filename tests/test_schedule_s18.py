"""S18 unit tests: exact DP vs brute force, deferred rules, pairing, equivariance."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stardeep.ml.schedule import SetResidualNet, encode_state_and_candidates
from stardeep.sim.schedule import (
    END_DAY_ACTION,
    ExactDPSolver,
    Order,
    ScheduleScenario,
    build_exogenous_table,
    brute_force_value,
    eval_policy_paired,
    generate_scenario,
    greedy_action,
    initial_state,
    legal_actions,
    sample_transition_paired,
)


class TestScheduleS18(unittest.TestCase):
    def test_exact_dp_matches_brute_force_on_small_scenarios(self) -> None:
        rng = np.random.default_rng(161801)
        for stoch in (False, True):
            for h in (2, 4):
                sc = generate_scenario(rng, 1, n_orders=4, budget_h=h, stochastic=stoch)
                for alpha in (0.0, 0.5, 1.0):
                    s0 = initial_state(sc)
                    bf = brute_force_value(sc, s0, alpha)
                    dp = ExactDPSolver(sc, alpha).value(s0, depth=12)
                    self.assertAlmostEqual(bf, dp, places=6, msg=f"stoch={stoch} h={h} alpha={alpha}")

    def test_deferred_order_pays_zero_on_day_1_and_removed_on_attempt(self) -> None:
        sc = ScheduleScenario(
            scenario_id=99,
            orders=(Order(region=0, margin=100.0, deferred=True),),
            budget_h=2,
            stochastic=False,
            initial_z=0,
        )
        s0 = initial_state(sc)
        tbl = build_exogenous_table(np.random.default_rng(7))
        # End day 0 -> day 1. Attempt deferred order on day 1 -> legal, removed, payout 0!
        s1, r0, p0 = sample_transition_paired(sc, s0, END_DAY_ACTION, 1.0, tbl)
        self.assertEqual((s1.day, r0, p0), (1, 0.0, None))
        s2, r1, p1 = sample_transition_paired(sc, s1, 0, 1.0, tbl)
        self.assertEqual(r1, 0.0)
        self.assertIsNone(p1)
        self.assertEqual(s2.remaining_mask, 0)

        # Attempting on day 0 pays full utility and marks payout day 1.
        s0a, r0a, p0a = sample_transition_paired(sc, s0, 0, 1.0, tbl)
        self.assertEqual(r0a, 100.0)
        self.assertEqual(p0a, 1)
        self.assertEqual(s0a.remaining_mask, 0)

    def test_paired_evaluation_uses_independent_exogenous_table(self) -> None:
        rng = np.random.default_rng(42)
        sc = generate_scenario(rng, 2, n_orders=6, budget_h=6, stochastic=True)
        exo = [build_exogenous_table(np.random.default_rng(100 + i)) for i in range(8)]
        r_g = eval_policy_paired(sc, 0.5, lambda sc, s, a: (greedy_action(sc, s, a), False), exo)
        r_dp = eval_policy_paired(sc, 0.5, lambda sc, s, a: (ExactDPSolver(sc, a).best_action(s, 4)[0], False), exo)
        self.assertGreaterEqual(r_dp["mean_utility"] + 1e-6, r_g["mean_utility"])

    def test_set_residual_net_is_permutation_equivariant(self) -> None:
        rng = np.random.default_rng(11)
        sc = generate_scenario(rng, 3, n_orders=6, budget_h=6, stochastic=True)
        s0 = initial_state(sc)
        q4 = ExactDPSolver(sc, 0.5).q_all(s0, 4)
        feat, acts = encode_state_and_candidates(sc, s0, 0.5, q4)
        self.assertEqual(len(acts), len(legal_actions(s0, 6)))
        torch.manual_seed(11)
        net = SetResidualNet()
        y0 = net(torch.from_numpy(feat)).detach().numpy()
        perm = rng.permutation(len(acts))
        y_perm = net(torch.from_numpy(feat[perm])).detach().numpy()
        np.testing.assert_allclose(y_perm, y0[perm], atol=1e-5)


if __name__ == "__main__":
    unittest.main()

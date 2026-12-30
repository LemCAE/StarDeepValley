"""S18 permutation-equivariant variable-length residual value scorer (Q4 + r_hat)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from stardeep.sim.schedule import (
    END_DAY_ACTION,
    ScheduleScenario,
    ScheduleState,
    extra_delay_prob,
    legal_actions,
    order_utility,
)

STATE_DIM = 8
CAND_DIM = 9
SCALE = 40.0


def encode_state_and_candidates(
    scenario: ScheduleScenario,
    state: ScheduleState,
    alpha: float,
    q4_map: dict[int, float] | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Build [num_legal, STATE_DIM + CAND_DIM] matrix in a permutation-equivariant way."""
    acts = legal_actions(state, len(scenario.orders))
    if not acts:
        return np.zeros((0, STATE_DIM + CAND_DIM), dtype=np.float32), []
    n_rem = sum((state.remaining_mask >> i) & 1 for i in range(len(scenario.orders)))
    p_delay = extra_delay_prob(state.z, scenario.stochastic)
    s_feat = np.array([
        float(state.day),
        float(state.time_left) / max(1.0, scenario.budget_h),
        float(state.energy_left) / max(1.0, scenario.budget_h),
        float(state.z),
        float(p_delay),
        float(alpha),
        float(n_rem) / 16.0,
        float(scenario.budget_h) / 6.0,
    ], dtype=np.float32)

    rows = []
    for a in acts:
        if a == END_DAY_ACTION:
            q4 = (q4_map[a] / SCALE) if (q4_map is not None and a in q4_map) else 0.0
            c_feat = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, q4], dtype=np.float32)
        else:
            o = scenario.orders[a]
            travel = 1.0 if o.region != state.region else 0.0
            base_cost = 1.0 + travel
            on_time = 1.0 if ((not o.deferred) or state.day == 0) else 0.0
            fits = 1.0 if base_cost <= state.time_left else 0.0
            u = order_utility(o, alpha) / SCALE
            q4 = (q4_map[a] / SCALE) if (q4_map is not None and a in q4_map) else 0.0
            c_feat = np.array([
                0.0,
                travel,
                base_cost / 2.0,
                1.0 if o.deferred else 0.0,
                on_time,
                fits,
                o.margin / SCALE,
                u,
                q4,
            ], dtype=np.float32)
        rows.append(np.concatenate([s_feat, c_feat]))
    return np.stack(rows, axis=0), acts


class SetResidualNet(nn.Module):
    """Shared candidate encoder with mean+max set pooling (permutation equivariant)."""

    def __init__(self, in_dim: int = STATE_DIM + CAND_DIM, hidden: int = 48) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N_candidates, in_dim] -> [N_candidates] scores."""
        h = self.enc(x)
        h_mean = h.mean(dim=0, keepdim=True).expand_as(h)
        h_max = h.max(dim=0, keepdim=True).values.expand_as(h)
        out = self.head(torch.cat([h, h_mean, h_max], dim=-1))
        return out.squeeze(-1)


def score_candidates(model: SetResidualNet, feat: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        x = torch.from_numpy(feat)
        return model(x).numpy()

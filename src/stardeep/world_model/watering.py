"""K03 synthetic care process. A wet day advances all crops by one growth day."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CareProcess:
    first: float
    after_dry: float
    after_wet: float

    def __post_init__(self):
        if not all(0 <= p <= 1 for p in (self.first, self.after_dry, self.after_wet)):
            raise ValueError("Invalid probability")

    @classmethod
    def stationary(cls, p, rho):
        if not 0 <= rho <= 1:
            raise ValueError("Invalid persistence")
        return cls(p, (1-rho)*p, rho+(1-rho)*p)

    @classmethod
    def fit(cls, paths):
        """Empirical initial and transition probabilities, never join episode boundaries."""
        paths = [np.asarray(row, dtype=int) for row in paths if len(row)]
        if not paths:
            raise ValueError("No observations")
        counts = np.zeros((2,2), int)
        for row in paths:
            np.add.at(counts, (row[:-1], row[1:]), 1)
        if not counts.sum(axis=1).all():
            raise ValueError("Need transitions from both states")
        return cls(float(np.mean([row[0] for row in paths])), *(counts[:,1]/counts.sum(axis=1)))

    def sample(self, days, rng):
        if days < 0:
            raise ValueError("Negative horizon")
        prob = self.first
        path = []
        for draw in rng.random(days):
            wet = int(draw < prob)
            path.append(wet)
            prob = self.after_wet if wet else self.after_dry
        return path

    def distribution(self, days):
        """Return P(W=w) for w=0,...,days by propagating joint mass (last state, W)."""
        if days < 0:
            raise ValueError("Negative horizon")
        if days == 0:
            return np.ones(1)
        dry = np.zeros(days+1)
        wet = np.zeros_like(dry)
        dry[0], wet[1] = 1-self.first, self.first
        for _ in range(1, days):
            new_wet = np.zeros_like(wet)
            new_wet[1:] = self.after_dry*dry[:-1] + self.after_wet*wet[:-1]
            dry = (1-self.after_dry)*dry + (1-self.after_wet)*wet
            wet = new_wet
        return dry+wet

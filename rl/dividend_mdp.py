"""The dividend problem as a small Markov decision process (MDP).

Time is split into short periods. In each period the insurer earns one
"unit" of premium, h = c * dt, and its board makes one yes/no decision:

    action 0  keep:  the premium stays in the company
    action 1  pay:   the premium is paid out as a dividend (reward h)

Then the period's claims arrive (a Poisson(lam dt) number of exponential claims).
If the surplus drops below zero the insurer is ruined and dividends stop.

Why this action set? Gerber's optimal strategy, for any starting surplus up to
the barrier b*, does exactly this: keep premiums while the surplus is below b*,
pay them out as they arrive once it reaches b*. So the best policy in this
MDP is a threshold ("pay once the surplus is high enough"), and as the period
shrinks it becomes Gerber's barrier strategy.

To keep the MDP finite, surplus lives on a grid of the same step h:

* State i       surplus i * h, for i = 0, 1, ..., n-1
* Action a      0 (keep) or 1 (pay h; only possible if i >= 1)
* Next state    i - a + 1 - (claims in grid steps, rounded up)
                below zero is ruin; above the top of the grid is capped
* Discounting   gamma = exp(-delta dt) per period

Two ways to use the MDP:
* ``P`` (transition probabilities) for exact dynamic programming, and
* ``step`` (sample one transition) for Q-learning, which never sees ``P``.
Both describe exactly the same dynamics, so DP gives the exact answer that
Q-learning is trying to learn.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


class DividendMDP:
    def __init__(self, lam=1.0, mean_claim=1.0, c=1.5, delta=0.1, h=0.1, x_max=5.0):
        self.lam, self.mean_claim, self.c, self.delta, self.h = lam, mean_claim, c, delta, h
        self.n = int(round(x_max / h)) + 1  # number of surplus levels
        self.dt = h / c  # period length: premiums earn exactly one grid step
        self.gamma = np.exp(-delta * self.dt)  # discount factor per period
        self.claim_probs = self._claim_step_probabilities()
        self.P = self._transition_matrix()

    @property
    def surplus(self) -> np.ndarray:
        """Surplus value of each state."""
        return self.h * np.arange(self.n)

    def _claim_step_probabilities(self) -> np.ndarray:
        """q[m] = P(the period's total claims round up to m grid steps), m = 0..n+1.

        No claims (probability e^{-lam dt}) gives m = 0. Given N >= 1 claims the
        total is Gamma(N, mean_claim). Rounding up is the conservative choice.
        """
        mean_count = self.lam * self.dt
        n_max = int(stats.poisson.ppf(1 - 1e-12, mean_count)) + 1  # higher counts: prob < 1e-12
        edges = self.h * np.arange(self.n + 2)  # 0, h, 2h, ...
        cdf = np.full(edges.size, stats.poisson.pmf(0, mean_count))
        for N in range(1, n_max + 1):
            cdf += stats.poisson.pmf(N, mean_count) * stats.gamma.cdf(edges, N, scale=self.mean_claim)
        return np.diff(cdf, prepend=0.0)  # q[0] = P(no claims), q[m] = P((m-1)h < S <= m h)

    def _transition_matrix(self) -> np.ndarray:
        """P[j, k] = probability that surplus level j (after any dividend) leads to state k.

        Each row sums to 1 - P(ruin): the missing probability is ruin.
        """
        n, q = self.n, self.claim_probs
        P = np.zeros((n, n))
        for j in range(n):
            for m in range(j + 2):  # claims of m steps leave j + 1 - m >= 0
                P[j, min(j + 1 - m, n - 1)] += q[m]
        return P

    def step(self, i: int, a: int, rng) -> int | None:
        """Sample the next state after action a in state i. Returns None on ruin."""
        n_claims = rng.poisson(self.lam * self.dt)
        claims = rng.gamma(n_claims, self.mean_claim) if n_claims > 0 else 0.0
        nxt = i - a + 1 - int(np.ceil(claims / self.h))
        if nxt < 0:
            return None
        return min(nxt, self.n - 1)

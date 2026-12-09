"""Monte Carlo estimators of ruin probabilities.

Three estimators, in increasing order of sophistication:

1. ``finite_horizon``   -- simulate surplus paths on [0, T] (what a capital model
                           does). Estimates psi(u, T) <= psi(u).
2. ``pollaczek_khinchine`` -- infinite-horizon crude Monte Carlo. The maximum of
                           the claim-surplus process is a geometric sum of iid
                           ladder heights with the integrated-tail law, so
                           psi(u) = P(Y_1 + ... + Y_N > u),  P(N = n) = (1-rho) rho^n.
                           Works for any claim law, heavy tails included.
3. ``importance_sampling`` -- Siegmund's algorithm. Simulate under the Lundberg
                           (Esscher) change of measure, where ruin is certain, and
                           re-weight:  psi(u) = E_Q[exp(-R S_tau)].
                           Bounded relative error as u -> inf; light tails only.

Every estimator is evaluated on a whole grid of capital levels ``u`` from one
set of simulated paths.

Notation: S(t) = sum of claims - c t is the claim-surplus process; ruin with
initial capital u happens iff sup_t S(t) > u.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import CramerLundberg
from .theory import adjustment_coefficient


@dataclass
class RuinEstimate:
    u: np.ndarray
    psi: np.ndarray
    se: np.ndarray
    method: str
    n: int

    def ci(self, z: float = 1.96):
        return np.maximum(self.psi - z * self.se, 0.0), self.psi + z * self.se

    @property
    def relative_error(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.psi > 0, self.se / self.psi, np.inf)


def _tail_probabilities(maxima: np.ndarray, u: np.ndarray, method: str) -> RuinEstimate:
    """psi(u) = P(max > u) with binomial standard errors."""
    n = maxima.size
    m_sorted = np.sort(maxima)
    psi = 1.0 - np.searchsorted(m_sorted, u, side="right") / n
    se = np.sqrt(psi * (1 - psi) / n)
    return RuinEstimate(u, psi, se, method, n)


# ---------------------------------------------------------------------------
# 1. Finite-horizon path simulation
# ---------------------------------------------------------------------------
def finite_horizon_maxima(model: CramerLundberg, T: float, n_paths: int, rng) -> np.ndarray:
    """max_{t <= T} S(t) for each path. Ruin can only occur at claim instants."""
    lam, c, claims = model.lam, model.c, model.claims
    t = np.zeros(n_paths)
    s = np.zeros(n_paths)
    running_max = np.zeros(n_paths)
    active = np.arange(n_paths)
    while active.size:
        w = rng.exponential(1.0 / lam, active.size)
        t_next = t[active] + w
        keep = t_next <= T  # paths whose next claim falls beyond T are finished
        active, w = active[keep], w[keep]
        t[active] = t_next[keep]
        s[active] += claims.sample(rng, active.size) - c * w
        running_max[active] = np.maximum(running_max[active], s[active])
    return running_max


def finite_horizon(model: CramerLundberg, u, T: float, n_paths: int, rng) -> RuinEstimate:
    u = np.atleast_1d(np.asarray(u, dtype=float))
    maxima = finite_horizon_maxima(model, T, n_paths, rng)
    return _tail_probabilities(maxima, u, f"Path simulation, T = {T:g}")


# ---------------------------------------------------------------------------
# 2. Pollaczek–Khinchine (infinite horizon, crude)
# ---------------------------------------------------------------------------
def pollaczek_khinchine(model: CramerLundberg, u, n: int, rng) -> RuinEstimate:
    model.check_net_profit()
    u = np.atleast_1d(np.asarray(u, dtype=float))
    rho = model.rho
    N = rng.geometric(1.0 - rho, n) - 1  # P(N = k) = (1 - rho) rho^k, k >= 0
    ladder = model.claims.sample_equilibrium(rng, int(N.sum()))
    maxima = np.bincount(np.repeat(np.arange(n), N), weights=ladder, minlength=n)
    return _tail_probabilities(maxima, u, "Pollaczek–Khinchine MC")


# ---------------------------------------------------------------------------
# 3. Importance sampling (Siegmund / Lundberg change of measure)
# ---------------------------------------------------------------------------
def importance_sampling(model: CramerLundberg, u, n: int, rng, R: float | None = None) -> RuinEstimate:
    """Unbiased psi(u) for every u in the grid from one batch of tilted paths.

    Under Q claims arrive at rate lam M_X(R) with Esscher-tilted sizes, S drifts
    to +inf, and the likelihood ratio at the first passage over u is
    exp(-R S_tau(u)). The first passage over u is the first *record* of S
    above u, so each new record value s is the estimate for every level in
    [previous record, s).
    """
    u = np.sort(np.atleast_1d(np.asarray(u, dtype=float)))
    if np.any(u < 0):
        raise ValueError("capital levels must be non-negative")
    R = adjustment_coefficient(model) if R is None else R
    lam_q = model.lam * model.claims.mgf(R)
    c, claims, k = model.c, model.claims, u.size

    # Difference arrays: add a weight to a contiguous range of u-levels in O(1).
    d1 = np.zeros(k + 1)
    d2 = np.zeros(k + 1)
    s = np.zeros(n)
    record = np.zeros(n)
    lo_idx = np.zeros(n, dtype=int)  # first level not yet crossed, per path
    active = np.arange(n)
    while active.size:
        w = rng.exponential(1.0 / lam_q, active.size)
        s[active] += claims.sample_tilted(rng, active.size, R) - c * w
        sa = s[active]
        new_rec = sa > record[active]
        if new_rec.any():
            idx = active[new_rec]
            val = s[idx]
            a = lo_idx[idx]
            b = np.searchsorted(u, val, side="left")  # levels with u < val are crossed
            crossed = b > a
            idx, val, a, b = idx[crossed], val[crossed], a[crossed], b[crossed]
            wgt = np.exp(-R * val)
            np.add.at(d1, a, wgt)
            np.add.at(d1, b, -wgt)
            np.add.at(d2, a, wgt**2)
            np.add.at(d2, b, -(wgt**2))
            lo_idx[idx] = b
            record[active[new_rec]] = sa[new_rec]
        active = active[lo_idx[active] < k]

    m1 = np.cumsum(d1)[:k] / n
    m2 = np.cumsum(d2)[:k] / n
    se = np.sqrt(np.maximum(m2 - m1**2, 0.0) / n)
    return RuinEstimate(u, m1, se, "Importance sampling", n)


# ---------------------------------------------------------------------------
# Paths for plotting
# ---------------------------------------------------------------------------
def sample_paths(model: CramerLundberg, u: float, T: float, n_paths: int, rng):
    """Return a list of (times, surplus) step paths, stopped at ruin."""
    paths = []
    for _ in range(n_paths):
        times, values = [0.0], [u]
        t, level = 0.0, u
        while True:
            w = rng.exponential(1.0 / model.lam)
            if t + w > T:
                times.append(T)
                values.append(level + model.c * (T - t))
                break
            t += w
            level += model.c * w
            times.append(t)
            values.append(level)  # just before the claim
            level -= model.claims.sample(rng, 1)[0]
            times.append(t)
            values.append(level)  # just after the claim
            if level < 0:
                break
        paths.append((np.array(times), np.array(values)))
    return paths

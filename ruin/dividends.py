"""Optimal dividends in the Cramér–Lundberg model: the closed-form benchmark.

The problem (de Finetti, 1957)
------------------------------
An insurer pays dividends to its shareholders out of its surplus. It wants to
maximise the expected present value of all dividends paid before ruin:

    V(x) = max over strategies of  E[ sum of e^(-delta t) x (dividend paid at t) ]

where x is the starting surplus and delta is the discount rate. Paying out early
is good (money now is worth more than money later), but paying out too much
makes ruin more likely, which ends all future dividends.

The answer for exponential claims (Gerber, 1969)
------------------------------------------------
The optimal strategy is a *barrier strategy* at some level b*: whenever the
surplus is above b*, pay out the excess; below b*, pay nothing. Its value is

    V(x; b) = g(x) / g'(b)            for 0 <= x <= b
    V(x; b) = (x - b) + V(b; b)       for x > b       (pay the excess at once)

    g(x) = (r1 + beta) e^(r1 x) - (r2 + beta) e^(r2 x)

where beta = 1 / mean claim, and r1 > 0 > r2 are the roots of

    c r^2 + (c beta - lam - delta) r - delta beta = 0.

The best barrier b* is the one that minimises g'(b), i.e. solves g''(b) = 0:

    b* = ln[ r2^2 (r2 + beta) / (r1^2 (r1 + beta)) ] / (r1 - r2)

(If this is negative, b* = 0: it is optimal to pay out everything immediately.)
"""

from __future__ import annotations

import numpy as np


def _roots(lam: float, mean_claim: float, c: float, delta: float) -> tuple[float, float]:
    """Roots r1 > 0 > r2 of  c r^2 + (c beta - lam - delta) r - delta beta = 0."""
    beta = 1.0 / mean_claim
    A, B, C = c, c * beta - lam - delta, -delta * beta
    disc = np.sqrt(B * B - 4 * A * C)
    return (-B + disc) / (2 * A), (-B - disc) / (2 * A)


def optimal_barrier(lam: float, mean_claim: float, c: float, delta: float) -> float:
    """Gerber's optimal dividend barrier b*."""
    beta = 1.0 / mean_claim
    r1, r2 = _roots(lam, mean_claim, c, delta)
    b = np.log(r2**2 * (r2 + beta) / (r1**2 * (r1 + beta))) / (r1 - r2)
    return max(float(b), 0.0)


def barrier_value(x, b: float, lam: float, mean_claim: float, c: float, delta: float):
    """Expected discounted dividends V(x; b) from a barrier strategy at level b."""
    beta = 1.0 / mean_claim
    r1, r2 = _roots(lam, mean_claim, c, delta)

    def g(y):
        return (r1 + beta) * np.exp(r1 * y) - (r2 + beta) * np.exp(r2 * y)

    def g_prime(y):
        return (r1 + beta) * r1 * np.exp(r1 * y) - (r2 + beta) * r2 * np.exp(r2 * y)

    x = np.asarray(x, dtype=float)
    below = g(np.minimum(x, b)) / g_prime(b)  # value of starting at min(x, b)
    excess = np.maximum(x - b, 0.0)  # paid out immediately if x > b
    return below + excess


def simulate_barrier_value(x0: float, b: float, lam: float, mean_claim: float, c: float,
                           delta: float, n_paths: int, rng) -> tuple[float, float]:
    """Monte Carlo estimate of V(x0; b), as an independent check of the formula.

    Between claims the surplus rises at rate c until it reaches b; from then on
    every premium is paid straight out as a dividend (at rate c). A claim knocks
    the surplus down; if it goes below zero the insurer is ruined and dividends
    stop. Returns (estimate, standard error).
    """
    t_max = np.log(1e9) / delta  # after this, remaining dividends are worth < 1e-9 c/delta
    x = np.full(n_paths, float(x0))
    t = np.zeros(n_paths)
    total = np.maximum(x - b, 0.0)  # pay any excess over the barrier at time 0
    x = np.minimum(x, b)
    alive = np.ones(n_paths, dtype=bool)

    while alive.any():
        idx = np.flatnonzero(alive)
        wait = rng.exponential(1.0 / lam, idx.size)  # time until the next claim
        t0 = t[idx]
        s = (b - x[idx]) / c  # time needed to climb back to the barrier
        # Dividends flow at rate c from time t0 + s until the claim at t0 + wait.
        paid = np.where(
            wait > s,
            c * (np.exp(-delta * (t0 + s)) - np.exp(-delta * (t0 + wait))) / delta,
            0.0,
        )
        total[idx] += paid
        t[idx] = t0 + wait
        x[idx] = np.minimum(x[idx] + c * wait, b) - rng.exponential(mean_claim, idx.size)
        alive[idx] = (x[idx] >= 0) & (t[idx] < t_max)

    return float(total.mean()), float(total.std(ddof=1) / np.sqrt(n_paths))

"""Analytical results for the infinite-horizon ruin probability psi(u).

Light-tailed claims
-------------------
The adjustment coefficient R > 0 is the positive root of the Lundberg equation

    lam (M_X(r) - 1) = c r.

* Lundberg inequality:         psi(u) <= exp(-R u)                for all u >= 0
* Cramér–Lundberg asymptotic:  psi(u) ~  C exp(-R u)              as u -> inf
      with C = (c - lam E[X]) / (lam M_X'(R) - c)
* Exponential claims (exact):  psi(u) = (lam / (c beta)) exp(-(beta - lam/c) u)

Heavy-tailed (subexponential) claims
------------------------------------
No R exists. Instead (Embrechts & Veraverbeke, 1982)

    psi(u) ~ lam / (c - lam E[X]) * int_u^inf P(X > x) dx       as u -> inf

so ruin decays like the claims' integrated tail, i.e. polynomially for Pareto.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from .claims import Exponential
from .model import CramerLundberg


def lundberg_function(model: CramerLundberg, r: float) -> float:
    """h(r) = lam (M_X(r) - 1) - c r.  Convex, h(0) = 0, h'(0) < 0 under net profit."""
    return model.lam * (model.claims.mgf(r) - 1.0) - model.c * r


def adjustment_coefficient(model: CramerLundberg) -> float:
    """Solve the Lundberg equation for its unique positive root R."""
    model.check_net_profit()
    claims = model.claims
    if not claims.is_light_tailed:
        raise ValueError(f"{claims.name} is heavy-tailed: no adjustment coefficient exists")

    h = lambda r: lundberg_function(model, r)  # noqa: E731

    # Upper bracket: push towards r_sup (or double, if the mgf is entire) until h > 0.
    if np.isfinite(claims.r_sup):
        hi, k = None, 1
        while k < 60:
            cand = claims.r_sup * (1 - 2.0**-k)
            if h(cand) > 0:
                hi = cand
                break
            k += 1
        if hi is None:  # mgf stays finite at r_sup and h never turns positive
            raise ValueError("No adjustment coefficient: h(r) < 0 on the whole mgf domain")
    else:
        hi = 1.0 / claims.mean
        while h(hi) <= 0:
            hi *= 2.0

    # Lower bracket: a point to the right of 0 where h is still negative.
    lo = hi / 2
    while h(lo) >= 0:
        lo /= 2
    return optimize.brentq(h, lo, hi, xtol=1e-14, rtol=1e-12)


def lundberg_bound(u, R: float):
    """Lundberg's inequality: psi(u) <= exp(-R u)."""
    return np.exp(-R * np.asarray(u, dtype=float))


def cramer_constant(model: CramerLundberg, R: float) -> float:
    """C in psi(u) ~ C exp(-R u)."""
    return (model.c - model.expected_claims_rate) / (model.lam * model.claims.mgf_prime(R) - model.c)


def cramer_lundberg_approx(model: CramerLundberg, u, R: float | None = None):
    R = adjustment_coefficient(model) if R is None else R
    return cramer_constant(model, R) * lundberg_bound(u, R)


def exact_ruin_exponential(model: CramerLundberg, u):
    """Closed-form psi(u) for exponential claims."""
    if not isinstance(model.claims, Exponential):
        raise TypeError("closed form is only available for exponential claims")
    beta = model.claims.beta
    u = np.asarray(u, dtype=float)
    return model.lam / (model.c * beta) * np.exp(-(beta - model.lam / model.c) * u)


def subexponential_approx(model: CramerLundberg, u):
    """Embrechts–Veraverbeke asymptotic for heavy-tailed claims."""
    model.check_net_profit()
    return model.lam / (model.c - model.expected_claims_rate) * model.claims.integrated_tail(u)


def capital_for_target(R: float, target: float, C: float = 1.0) -> float:
    """Initial capital u at which C exp(-R u) equals the target ruin probability."""
    return np.log(C / target) / R

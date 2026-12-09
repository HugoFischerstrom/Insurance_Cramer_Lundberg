"""Checks against closed-form results and internal consistency.

Monte Carlo comparisons use a 4-standard-error tolerance and fixed seeds.
"""

import numpy as np
import pytest

from ruin import (
    Capped,
    CramerLundberg,
    Exponential,
    Gamma,
    Pareto,
    Scaled,
    adjustment_coefficient,
    cramer_constant,
    cramer_lundberg_approx,
    exact_ruin_exponential,
    excess_of_loss,
    finite_horizon,
    importance_sampling,
    lundberg_bound,
    pollaczek_khinchine,
    quota_share,
)

THETA, XI = 0.2, 0.3
U = np.array([0.0, 5.0, 10.0, 20.0, 40.0])


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def expo():
    return CramerLundberg.from_loading(1.0, Exponential(1.0), THETA)


def within(est, truth, k=4.0):
    return np.all(np.abs(est.psi - truth) <= k * est.se + 1e-12)


# ---- theory -----------------------------------------------------------------
def test_adjustment_coefficient_exponential(expo):
    # R = beta theta / (1 + theta)
    assert adjustment_coefficient(expo) == pytest.approx(THETA / (1 + THETA), rel=1e-10)


@pytest.mark.parametrize("claims", [Gamma(0.5), Gamma(3.0), Capped(Pareto(2.5), 5.0)])
def test_adjustment_coefficient_solves_lundberg_equation(claims):
    m = CramerLundberg.from_loading(1.0, claims, THETA)
    R = adjustment_coefficient(m)
    assert R > 0
    assert m.lam * (claims.mgf(R) - 1) == pytest.approx(m.c * R, rel=1e-8)


def test_cramer_lundberg_is_exact_for_exponential(expo):
    assert np.allclose(cramer_lundberg_approx(expo, U), exact_ruin_exponential(expo, U))
    assert cramer_constant(expo, adjustment_coefficient(expo)) == pytest.approx(1 / (1 + THETA))


def test_heavy_tail_has_no_adjustment_coefficient():
    m = CramerLundberg.from_loading(1.0, Pareto(2.5), THETA)
    with pytest.raises(ValueError):
        adjustment_coefficient(m)


def test_net_profit_condition_enforced():
    m = CramerLundberg.from_loading(1.0, Exponential(1.0), -0.05)
    with pytest.raises(ValueError):
        adjustment_coefficient(m)


# ---- estimators ---------------------------------------------------------------
def test_pk_matches_exact(expo, rng):
    est = pollaczek_khinchine(expo, U, 400_000, rng)
    assert within(est, exact_ruin_exponential(expo, U))


def test_is_matches_exact(expo, rng):
    u = np.linspace(0, 80, 17)
    est = importance_sampling(expo, u, 20_000, rng)
    assert within(est, exact_ruin_exponential(expo, u))
    assert np.all(est.relative_error < 0.01)  # bounded relative error deep in the tail


def test_is_matches_pk_for_gamma(rng):
    m = CramerLundberg.from_loading(1.0, Gamma(0.5), THETA)
    pk = pollaczek_khinchine(m, U, 400_000, rng)
    is_ = importance_sampling(m, U, 20_000, rng)
    assert np.all(np.abs(pk.psi - is_.psi) <= 4 * np.hypot(pk.se, is_.se))


def test_lundberg_bound_holds(rng):
    for claims in [Exponential(1.0), Gamma(0.5), Gamma(3.0)]:
        m = CramerLundberg.from_loading(1.0, claims, THETA)
        R = adjustment_coefficient(m)
        est = importance_sampling(m, U, 20_000, rng, R)
        assert np.all(est.psi <= lundberg_bound(U, R) + 4 * est.se)


def test_finite_horizon_below_infinite_horizon(expo, rng):
    short = finite_horizon(expo, U, 10.0, 100_000, rng)
    long = finite_horizon(expo, U, 1_000.0, 100_000, rng)
    exact = exact_ruin_exponential(expo, U)
    assert np.all(short.psi[1:] < long.psi[1:])
    assert within(long, exact)


def test_pk_matches_path_simulation_for_pareto(rng):
    # Heavy tails: compare the two estimators that do not rely on an mgf.
    m = CramerLundberg.from_loading(1.0, Pareto(2.5), THETA)
    u = np.array([0.0, 2.0, 5.0])
    pk = pollaczek_khinchine(m, u, 400_000, rng)
    fh = finite_horizon(m, u, 3_000.0, 40_000, rng)
    assert np.all(fh.psi <= pk.psi + 4 * np.hypot(pk.se, fh.se))
    assert np.all(pk.psi - fh.psi < 0.02)  # nearly all ruin happens before T


# ---- samplers -----------------------------------------------------------------
@pytest.mark.parametrize(
    "claims",
    [Exponential(1.0), Gamma(0.5), Gamma(3.0), Pareto(3.5), Scaled(Gamma(2.0), 0.6),
     Capped(Exponential(1.0), 1.5), Capped(Pareto(2.5), 4.0)],
)
def test_equilibrium_sampler_mean(claims, rng):
    # Mean of the integrated-tail law: int_0^inf integrated_tail(x) dx / E[X], computed numerically.
    from scipy import integrate

    target = integrate.quad(lambda x: float(claims.integrated_tail(x)), 0, np.inf, limit=500)[0] / claims.mean
    y = claims.sample_equilibrium(rng, 400_000)
    assert y.mean() == pytest.approx(target, rel=0.02)


@pytest.mark.parametrize(
    "claims", [Exponential(1.0), Gamma(0.5), Scaled(Exponential(1.0), 0.5), Capped(Exponential(1.0), 1.5),
               Capped(Pareto(2.5), 4.0)]
)
def test_tilted_sampler_mean(claims, rng):
    # E_Q[Y] = M'(r) / M(r)
    m = CramerLundberg.from_loading(1.0, claims, THETA)
    r = 0.8 * adjustment_coefficient(m)
    y = claims.sample_tilted(rng, 400_000, r)
    assert y.mean() == pytest.approx(claims.mgf_prime(r) / claims.mgf(r), rel=0.01)


# ---- reinsurance ----------------------------------------------------------------
def test_quota_share_closed_form(expo):
    # Exponential claims: R(a) = 1/a - 1/c_a, with c_a the net premium rate.
    for a in [0.5, 0.626, 0.9]:
        net = quota_share(expo, a, XI)
        assert adjustment_coefficient(net) == pytest.approx(1 / a - 1 / net.c, rel=1e-8)


def test_full_retention_is_gross(expo):
    R = adjustment_coefficient(expo)
    assert adjustment_coefficient(quota_share(expo, 1.0, XI)) == pytest.approx(R)
    assert adjustment_coefficient(excess_of_loss(expo, 50.0, XI)) == pytest.approx(R, rel=1e-6)


def test_xl_beats_quota_share_at_equal_premium(expo):
    # For the same reinsurance premium, XL gives a larger R (Hesselager, 1990).
    qs = quota_share(expo, 0.7, XI)
    target_ceded = (1 - 0.7) * expo.claims.mean  # equal expected ceded loss => equal premium
    M = -np.log(target_ceded)  # E[(X - M)^+] = e^{-M} for Exp(1)
    xl = excess_of_loss(expo, M, XI)
    assert xl.c == pytest.approx(qs.c)
    assert adjustment_coefficient(xl) > adjustment_coefficient(qs)

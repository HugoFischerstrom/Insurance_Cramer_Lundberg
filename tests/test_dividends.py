"""Tests for the optimal-dividend part: Gerber's formula, the MDP, DP and Q-learning."""

import numpy as np
import pytest

from rl.dividend_mdp import DividendMDP
from rl.dynamic_programming import barrier_level, evaluate_policy, is_barrier_policy, value_iteration
from rl.q_learning import greedy_policy, q_learning
from ruin.dividends import barrier_value, optimal_barrier, simulate_barrier_value

PAR = dict(lam=1.0, mean_claim=1.0, c=2.0, delta=0.1)


# ---- Gerber's closed form ------------------------------------------------------
def test_smooth_fit_at_optimal_barrier():
    # At b*, one more unit of surplus is worth exactly one unit of dividend: V'(b*) = 1,
    # and b* is where V''(b*) = 0.
    b = optimal_barrier(**PAR)
    V = lambda x: float(barrier_value(x, b, **PAR))  # noqa: E731
    e = 1e-4
    assert (V(b) - V(b - e)) / e == pytest.approx(1.0, abs=1e-3)
    assert abs(V(b) - 2 * V(b - e) + V(b - 2 * e)) / e**2 < 1e-2


def test_optimal_barrier_beats_other_barriers():
    b = optimal_barrier(**PAR)
    best = float(barrier_value(0.0, b, **PAR))
    for other in [0.0, 1.0, 2.0, 3.0, 5.0, 6.0]:
        assert float(barrier_value(0.0, other, **PAR)) < best


def test_barrier_is_zero_when_paying_everything_is_best():
    assert optimal_barrier(lam=1.0, mean_claim=1.0, c=1.2, delta=0.1) == 0.0


def test_formula_matches_simulation():
    b = optimal_barrier(**PAR)
    est, se = simulate_barrier_value(2.0, b, **PAR, n_paths=100_000, rng=np.random.default_rng(7))
    assert abs(est - float(barrier_value(2.0, b, **PAR))) < 4 * se


# ---- The MDP -----------------------------------------------------------------------
def test_transition_matrix_is_valid():
    mdp = DividendMDP(**PAR, h=0.2, x_max=7.0)
    assert np.all(mdp.P >= 0)
    assert np.all(mdp.P.sum(axis=1) <= 1 + 1e-12)  # the missing mass is ruin
    assert mdp.claim_probs.sum() == pytest.approx(1.0, abs=1e-3)


def test_sampler_matches_transition_matrix():
    mdp = DividendMDP(**PAR, h=0.2, x_max=7.0)
    rng = np.random.default_rng(3)
    i, n = 10, 200_000
    counts = np.zeros(mdp.n + 1)  # last slot counts ruin
    for _ in range(n):
        nxt = mdp.step(i, 0, rng)
        counts[mdp.n if nxt is None else nxt] += 1
    expected = np.append(mdp.P[i], 1 - mdp.P[i].sum())
    assert np.max(np.abs(counts / n - expected)) < 0.005


# ---- Dynamic programming ----------------------------------------------------------
def test_dp_finds_a_barrier_policy():
    mdp = DividendMDP(**PAR, h=0.2, x_max=7.0)
    _, _, policy = value_iteration(mdp)
    assert is_barrier_policy(policy)


def test_policy_evaluation_reproduces_optimal_values():
    mdp = DividendMDP(**PAR, h=0.2, x_max=7.0)
    _, V, policy = value_iteration(mdp)
    assert np.allclose(evaluate_policy(mdp, policy), V, atol=1e-8)


def test_dp_converges_to_gerber():
    b_star = optimal_barrier(**PAR)
    gaps, barriers = [], []
    for h in [0.2, 0.05]:
        mdp = DividendMDP(**PAR, h=h, x_max=7.0)
        _, V, policy = value_iteration(mdp)
        below = mdp.surplus <= b_star
        gerber = barrier_value(mdp.surplus[below], b_star, **PAR)
        gaps.append(np.max(np.abs(V[below] - gerber) / gerber))
        barriers.append(barrier_level(mdp, policy))
    assert gaps[1] < gaps[0] and gaps[1] < 0.03
    assert abs(barriers[1] - b_star) < abs(barriers[0] - b_star)
    assert abs(barriers[1] - b_star) < 0.1


# ---- Q-learning ---------------------------------------------------------------------
def test_q_learning_is_near_optimal_on_a_coarse_grid():
    mdp = DividendMDP(**PAR, h=0.5, x_max=7.0)
    _, V, dp_policy = value_iteration(mdp)
    Q, _ = q_learning(mdp, 300_000, np.random.default_rng(0))
    policy = greedy_policy(Q)
    regret = (V - evaluate_policy(mdp, policy)) / V
    assert regret.mean() < 0.02 and regret.max() < 0.05
    # It keeps every premium well below the barrier, where the decision matters most.
    below = np.arange(mdp.n) < round(barrier_level(mdp, dp_policy) / mdp.h) - 1
    assert np.all(policy[below] == 0)

"""Exact solution of the dividend MDP by dynamic programming.

Q[i, a] is the value of taking action a in state i and behaving optimally after:

    Q[i, 0] =      gamma * sum_k P[i,   k] V[k]     keep the premium
    Q[i, 1] =  h + gamma * sum_k P[i-1, k] V[k]     pay it out (needs i >= 1)

    V[i]    = max(Q[i, 0], Q[i, 1])                 (Bellman equation)

Value iteration repeats these lines until V stops changing.
"""

from __future__ import annotations

import numpy as np

from .dividend_mdp import DividendMDP


def q_table(mdp: DividendMDP, V: np.ndarray) -> np.ndarray:
    """Q[i, a] for every state i and action a, given state values V."""
    continuation = mdp.gamma * (mdp.P @ V)  # value of continuing from each surplus level
    Q = np.empty((mdp.n, 2))
    Q[:, 0] = continuation  # keep: surplus stays at level i
    Q[1:, 1] = mdp.h + continuation[:-1]  # pay: reward h, surplus drops to level i - 1
    Q[0, 1] = -np.inf  # nothing to pay at zero surplus
    return Q


def value_iteration(mdp: DividendMDP, tol: float = 1e-10):
    """Return the optimal Q table, values V*, and policy (best action in each state)."""
    V = np.zeros(mdp.n)
    while True:
        Q = q_table(mdp, V)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            return Q, V_new, Q.argmax(axis=1)
        V = V_new


def evaluate_policy(mdp: DividendMDP, policy: np.ndarray) -> np.ndarray:
    """Exact value of a fixed policy, by solving V = reward + gamma P_policy V."""
    reward = policy * mdp.h
    level_after = np.arange(mdp.n) - policy  # surplus level after the dividend decision
    P_policy = mdp.P[level_after]
    return np.linalg.solve(np.eye(mdp.n) - mdp.gamma * P_policy, reward)


def barrier_level(mdp: DividendMDP, policy: np.ndarray) -> float:
    """Lowest surplus at which the policy pays (its barrier, if it is a barrier policy)."""
    pays = np.flatnonzero(policy == 1)
    return float(pays[0] * mdp.h) if pays.size else float("inf")


def is_barrier_policy(policy: np.ndarray) -> bool:
    """True if the policy keeps below some level and pays at every level from there up."""
    pays = np.flatnonzero(policy == 1)
    return bool(pays.size) and bool(np.all(policy[pays[0]:] == 1))

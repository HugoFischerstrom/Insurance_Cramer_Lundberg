"""Tabular Q-learning for the dividend problem.

Q-learning learns the same Q table as dynamic programming, but without knowing
the transition probabilities: it only sees sampled transitions (state, action,
reward, next state), as if it were running the insurer and watching what happens.

After each transition it nudges Q[i, a] towards a one-step target:

    target  = reward + gamma * max_a' Q[next, a']     (just `reward` if ruined)
    Q[i, a] <- Q[i, a] + alpha * (target - Q[i, a])

Design choices, kept deliberately simple:
* Exploring starts  every episode starts at a random surplus, so every state
                    gets visited, not just those a good policy would reach.
* epsilon-greedy    with probability epsilon take a random action, otherwise
                    the best one so far; epsilon falls linearly from 1 to 0.05.
* Step size         alpha = 1 / (visits to (i, a))^0.6: large at first, then
                    shrinking so the estimates settle down.
* Episode length    episodes are cut off after a fixed number of steps. A cut-off
                    is not ruin, so the target there still includes the future.
"""

from __future__ import annotations

import numpy as np

from .dividend_mdp import DividendMDP


def q_learning(mdp: DividendMDP, n_steps: int, rng, episode_length: int = 50,
               eps_start: float = 1.0, eps_end: float = 0.05, lr_power: float = 0.6,
               n_snapshots: int = 0):
    """Run Q-learning. Returns the Q table and snapshots of the greedy policy.

    Snapshots are (steps so far, greedy policy) pairs at log-spaced points,
    for plotting the learning curve.
    """
    n, h, gamma = mdp.n, mdp.h, mdp.gamma
    Q = np.zeros((n, 2))
    Q[0, 1] = -np.inf  # cannot pay anything at zero surplus
    visits = np.zeros((n, 2), dtype=np.int64)

    snapshot_at = set(np.geomspace(1000, n_steps, n_snapshots).astype(int)) if n_snapshots else set()
    snapshots = []

    i, t = int(rng.integers(n)), 0
    for step in range(1, n_steps + 1):
        # 1. Choose an action: explore or exploit.
        epsilon = eps_start + (eps_end - eps_start) * step / n_steps
        if i > 0 and rng.random() < epsilon:
            a = int(rng.integers(2))
        else:
            a = int(np.argmax(Q[i]))

        # 2. Act and see what happens.
        reward = a * h
        nxt = mdp.step(i, a, rng)

        # 3. Move Q[i, a] towards the one-step target.
        target = reward if nxt is None else reward + gamma * Q[nxt].max()
        visits[i, a] += 1
        alpha = 1.0 / visits[i, a] ** lr_power
        Q[i, a] += alpha * (target - Q[i, a])

        # 4. Continue the episode, or restart from a random surplus.
        t += 1
        if nxt is None or t >= episode_length:
            i, t = int(rng.integers(n)), 0
        else:
            i = nxt

        if step in snapshot_at:
            snapshots.append((step, Q.argmax(axis=1)))

    return Q, snapshots


def greedy_policy(Q: np.ndarray) -> np.ndarray:
    """The best action in each state according to Q (0 = keep, 1 = pay)."""
    return Q.argmax(axis=1)

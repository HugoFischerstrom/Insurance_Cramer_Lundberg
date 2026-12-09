"""Optimal dividends: Q-learning vs. dynamic programming vs. Gerber's barrier.

    python experiments/dividends.py            # full run (~3 min)
    python experiments/dividends.py --quick    # smoke test (~10 s)

Writes figures/fig6_dividend_policy.png, figures/fig7_dividend_learning.png
and results/dividends.md.
"""

from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np

# Shared plot style, paths and helpers from the ruin experiments.
from run_all import AQUA, BLUE, INK, INK2, ORANGE, RES, save

from ruin.dividends import barrier_value, optimal_barrier, simulate_barrier_value
from rl.dividend_mdp import DividendMDP
from rl.dynamic_programming import barrier_level, evaluate_policy, value_iteration
from rl.q_learning import greedy_policy, q_learning

# Model: claims arrive at rate 1 with mean size 1; premium rate c = 2 (a loading
# of theta = 100%); discount rate delta = 10% a year. These make the dividend
# decision matter enough to learn: paying everything out at once (b = 0) would
# lose about half the value.
PARAMS = dict(lam=1.0, mean_claim=1.0, c=2.0, delta=0.1)
H, X_MAX = 0.2, 7.0  # grid step and top of the grid for Q-learning
SEEDS = (0, 1, 2, 3, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_steps = 1_000_000 if args.quick else 10_000_000

    b_star = optimal_barrier(**PARAMS)
    print(f"Gerber's optimal barrier b* = {b_star:.3f}")

    # 1. Check Gerber's formula by simulation ------------------------------------
    rng = np.random.default_rng(2026)
    mc_x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    mc = [simulate_barrier_value(x, b_star, **PARAMS, n_paths=20_000 if args.quick else 200_000, rng=rng)
          for x in mc_x]

    # 2. Exact DP on the grid, and its convergence to Gerber as h -> 0 -----------
    mdp = DividendMDP(**PARAMS, h=H, x_max=X_MAX)
    Q_dp, V_dp, pol_dp = value_iteration(mdp)
    b_dp = barrier_level(mdp, pol_dp)

    conv = []
    for h in [0.5, 0.4, 0.25, 0.2, 0.1, 0.05] + ([] if args.quick else [0.025]):
        m = DividendMDP(**PARAMS, h=h, x_max=X_MAX)
        _, V, pol = value_iteration(m)
        below = m.surplus <= b_star
        gerber = barrier_value(m.surplus[below], b_star, **PARAMS)
        conv.append(dict(h=h, gamma=m.gamma, barrier=barrier_level(m, pol),
                         gap=float(np.max(np.abs(V[below] - gerber) / gerber))))

    # 3. Q-learning from simulated experience only ------------------------------
    runs = []
    for seed in SEEDS:
        t0 = time.perf_counter()
        Q, snaps = q_learning(mdp, n_steps, np.random.default_rng(seed), n_snapshots=25)
        secs = time.perf_counter() - t0
        pol = greedy_policy(Q)
        V_pi = evaluate_policy(mdp, pol)
        regret = (V_dp - V_pi) / V_dp
        curve = [(s, float(np.mean((V_dp - evaluate_policy(mdp, p)) / V_dp))) for s, p in snaps]
        below = np.arange(mdp.n) < round(b_dp / H) - 1
        runs.append(dict(seed=seed, Q=Q, policy=pol, V=V_pi, regret=regret, curve=curve, secs=secs,
                         barrier=barrier_level(mdp, pol), keeps_below=bool(np.all(pol[below] == 0))))
        print(f"  seed {seed}: barrier {runs[-1]['barrier']:.1f}, mean regret {regret.mean():.2%}, "
              f"max {regret.max():.2%} ({secs:.0f}s)")

    plot_policy(mdp, Q_dp, V_dp, runs[0], b_star, b_dp, mc_x, mc)
    plot_learning(runs, conv, b_star, n_steps)
    write_results(b_star, mc_x, mc, mdp, b_dp, conv, runs, n_steps)


# ---------------------------------------------------------------------------
def plot_policy(mdp, Q_dp, V_dp, run, b_star, b_dp, mc_x, mc):
    x = mdp.surplus
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1))

    # Left: how much better "keep" is than "pay", in each state. Positive => keep.
    # (State 0 cannot pay, and the top state is an edge effect of the grid: a premium
    # kept there is lost to the cap. Both are left out of the plot.)
    inner = slice(1, mdp.n - 1)
    gap_dp = Q_dp[inner, 0] - Q_dp[inner, 1]
    gap_ql = run["Q"][inner, 0] - run["Q"][inner, 1]
    a.axhline(0, color=INK, lw=0.8)
    a.plot(x[inner], gap_dp, color=INK, label="Exact (dynamic programming)")
    a.plot(x[inner], gap_ql, "o", color=ORANGE, mec="white", mew=1.0, label="Learned (Q-learning)")
    a.axvline(b_star, color=BLUE, ls="--", lw=1.2, label=f"Gerber barrier b* = {b_star:.2f}")
    a.set(xlabel="Surplus x", ylabel="Q(x, keep) − Q(x, pay)\n(above 0: keep the premium; below 0: pay it)")
    a.set_title("Q-learning finds where to stop keeping premiums")
    a.legend(loc="lower left")

    # Right: the value of each strategy.
    xs = np.linspace(0, b_star, 200)
    b.plot(xs, barrier_value(xs, b_star, **mdp_params(mdp)), color=BLUE, lw=1.6,
           label="Gerber's formula, V(x; b*)")
    b.plot(x, V_dp, color=INK, lw=1.2, label=f"Exact DP optimum on the grid (h = {mdp.h:g})")
    b.plot(x, run["V"], "o", color=ORANGE, mec="white", mew=1.0, ms=5, label="Value of the learned policy")
    est = np.array([m[0] for m in mc])
    se = np.array([m[1] for m in mc])
    b.errorbar(mc_x, est, yerr=1.96 * se, fmt="s", color=AQUA, mec="white", mew=1.0, ms=6, capsize=0,
               label="Simulated barrier strategy (check)")
    b.axvline(b_star, color=BLUE, ls="--", lw=1.2)
    b.set(xlabel="Initial surplus x", ylabel="Expected discounted dividends")
    b.set_title("The learned policy is almost exactly optimal")
    b.legend(loc="upper left")
    save(fig, "fig6_dividend_policy")


def plot_learning(runs, conv, b_star, n_steps):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    for k, run in enumerate(runs):
        s, r = zip(*run["curve"])
        a.loglog(s, np.array(r) * 100, "o-", color=ORANGE, mec="white", mew=1.0, ms=4,
                 alpha=1.0 if k == 0 else 0.45, label="Q-learning (one line per random seed)" if k == 0 else None)
    a.set(xlabel="Training steps (log scale)", ylabel="Mean regret, % of optimal value (log scale)")
    a.set_title("Learning curve: value lost vs. the exact optimum")
    a.legend(loc="lower left")

    h = np.array([c["h"] for c in conv])
    a_bar = np.array([c["barrier"] for c in conv])
    b.semilogx(h, a_bar, "o-", color=INK, mec="white", mew=1.0, label="Exact DP barrier on a grid of step h")
    b.axhline(b_star, color=BLUE, ls="--", lw=1.2, label=f"Gerber's continuous-time b* = {b_star:.2f}")
    b.set_xticks(h, [f"{v:g}" for v in h])
    b.minorticks_off()
    b.invert_xaxis()
    b.set(xlabel="Grid step h (log scale, finer to the right)", ylabel="Dividend barrier")
    b.set_title("The discrete problem converges to Gerber's")
    b.legend(loc="lower right")
    save(fig, "fig7_dividend_learning")


def mdp_params(mdp):
    return dict(lam=mdp.lam, mean_claim=mdp.mean_claim, c=mdp.c, delta=mdp.delta)


# ---------------------------------------------------------------------------
def write_results(b_star, mc_x, mc, mdp, b_dp, conv, runs, n_steps):
    L = ["# Optimal dividends: results\n",
         f"Model: λ = {PARAMS['lam']:g}, mean claim = {PARAMS['mean_claim']:g}, c = {PARAMS['c']:g}, "
         f"δ = {PARAMS['delta']:g}. Gerber's optimal barrier b* = {b_star:.3f}.\n",
         "## 1. Gerber's formula vs. simulation\n",
         "| x | formula V(x; b*) | simulated (± s.e.) |", "|---:|---:|---:|"]
    for x, (est, se) in zip(mc_x, mc):
        L.append(f"| {x:g} | {float(barrier_value(x, b_star, **PARAMS)):.4f} | {est:.4f} ± {se:.4f} |")

    L += ["\n## 2. Dynamic programming on the grid, as the grid gets finer\n",
          "| h | γ per period | DP barrier | max gap to Gerber's V on [0, b*] |", "|---:|---:|---:|---:|"]
    for c in conv:
        L.append(f"| {c['h']:g} | {c['gamma']:.4f} | {c['barrier']:.3f} | {c['gap']:.2%} |")

    L += [f"\n## 3. Q-learning (h = {mdp.h:g}, {mdp.n} states, {n_steps:,} steps per run; DP barrier = {b_dp:.2f})\n",
          "| seed | learned barrier | keeps everywhere below DP barrier | mean regret | max regret | runtime |",
          "|---:|---:|:---:|---:|---:|---:|"]
    for r in runs:
        L.append(f"| {r['seed']} | {r['barrier']:.2f} | {'yes' if r['keeps_below'] else 'no'} | "
                 f"{r['regret'].mean():.2%} | {r['regret'].max():.2%} | {r['secs']:.0f}s |")
    L.append("\nRegret = (optimal value − value of the learned policy) / optimal value, per starting state.")

    RES.mkdir(exist_ok=True)
    (RES / "dividends.md").write_text("\n".join(L) + "\n")
    print("  wrote results/dividends.md\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

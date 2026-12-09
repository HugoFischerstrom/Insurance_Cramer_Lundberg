"""Reproduce every figure and table in the README.

    python experiments/run_all.py            # full run (~1 min)
    python experiments/run_all.py --quick    # smaller samples, for a smoke test

Time is measured in units of the mean claim inter-arrival time (lam = 1) and
money in units of the mean gross claim (E[X] = 1), so u = 20 means capital
equal to twenty average claims.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ruin import (  # noqa: E402
    CramerLundberg,
    Exponential,
    Gamma,
    Pareto,
    adjustment_coefficient,
    capital_for_target,
    cramer_constant,
    cramer_lundberg_approx,
    exact_ruin_exponential,
    excess_of_loss,
    finite_horizon,
    importance_sampling,
    lundberg_bound,
    pollaczek_khinchine,
    quota_share,
    reinsurance_premium,
    sample_paths,
    subexponential_approx,
)

FIG = ROOT / "figures"
RES = ROOT / "results"

# Base portfolio and reinsurance pricing
LAM, THETA, XI = 1.0, 0.2, 0.3
TARGET = 0.005  # 1-in-200 ruin probability

# ---------------------------------------------------------------------------
# Plot style: light surface, recessive chrome, fixed categorical order
# ---------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
CRITICAL = "#dc3c3d"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "ytick.minor.size": 0,
        "lines.linewidth": 1.6,
        "lines.markersize": 5.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK2,
    }
)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"  wrote figures/{name}.png")


def ci_band(ax, est, color, label, marker="o", every=1):
    lo, hi = est.ci()
    ok = est.psi > 0
    ax.fill_between(est.u[ok], lo[ok].clip(1e-12), hi[ok], color=color, alpha=0.18, lw=0)
    ax.plot(est.u[ok][::every], est.psi[ok][::every], marker, color=color, ms=5.5,
            mec="white", mew=1.0, ls="none", label=label)


# ---------------------------------------------------------------------------
def fig1_paths_and_horizon(rng, n):
    model = CramerLundberg.from_loading(LAM, Exponential(1.0), THETA)
    u0 = 5.0
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})

    paths = sample_paths(model, u0, 150, 14, rng)
    for t, x in paths:
        ruined = x[-1] < 0
        a.plot(t, x, color=CRITICAL if ruined else BLUE, lw=1.0 if ruined else 0.8,
               alpha=0.95 if ruined else 0.45, zorder=3 if ruined else 2)
        if ruined:
            a.plot(t[-1], x[-1], "x", color=CRITICAL, ms=7, mew=2, zorder=4)
    a.axhline(0, color=INK, lw=0.8)
    a.plot([], [], color=BLUE, alpha=0.6, label="Survives to t = 150")
    a.plot([], [], color=CRITICAL, marker="x", mew=2, label="Ruined (x marks time of ruin)")
    a.set(xlabel="Time (expected number of claims)", ylabel="Surplus U(t)", xlim=(0, 150))
    a.set_title(f"Surplus paths, u = {u0:g}, θ = {THETA:g}, exponential claims")
    a.legend(loc="upper left")

    horizons = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    us = [5.0, 10.0, 20.0]
    colors = [BLUE, ORANGE, AQUA]
    for u, col in zip(us, colors):
        est = np.array([finite_horizon(model, u, T, n, rng).psi[0] for T in horizons])
        inf = float(exact_ruin_exponential(model, u))
        b.plot(horizons, est, "o-", color=col, mec="white", mew=1.0, label=f"u = {u:g}")
        b.axhline(inf, color=col, ls="--", lw=1.0)
        b.annotate(f"ψ({u:g}) = {inf:.3f}", (horizons[-1], inf), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=8.5, color=INK2)
    b.set_xscale("log")
    b.set(xlabel="Horizon T (log scale)", ylabel="ψ(u, T)", ylim=(0, 0.5))
    b.set_title("Finite-horizon ruin converges to ψ(u)")
    b.legend(loc="upper left", title="Simulated (dashed = exact ψ(u))", title_fontsize=8.5)
    b.margins(x=0.02)
    fig.text(0.5, -0.03, f"Simulated paths; {n:,} paths per point on the right.", ha="center",
             fontsize=8.5, color=INK2)
    save(fig, "fig1_paths_and_horizon")


# ---------------------------------------------------------------------------
def fig2_exponential_benchmark(rng, n_pk, n_is):
    model = CramerLundberg.from_loading(LAM, Exponential(1.0), THETA)
    R = adjustment_coefficient(model)
    u = np.linspace(0, 80, 41)

    t0 = time.perf_counter()
    pk = pollaczek_khinchine(model, u, n_pk, rng)
    t_pk = time.perf_counter() - t0
    t0 = time.perf_counter()
    is_ = importance_sampling(model, u, n_is, rng, R)
    t_is = time.perf_counter() - t0
    exact = exact_ruin_exponential(model, u)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    uu = np.linspace(0, 80, 400)
    a.semilogy(uu, lundberg_bound(uu, R), "--", color=BLUE, label=r"Lundberg bound  $e^{-Ru}$")
    a.semilogy(uu, exact_ruin_exponential(model, uu), color=INK, lw=1.4, label="Exact ψ(u)")
    ci_band(a, pk, AQUA, f"Crude MC (Pollaczek–Khinchine), n = {n_pk:,}", marker="s", every=2)
    ci_band(a, is_, ORANGE, f"Importance sampling, n = {n_is:,}", marker="o", every=2)
    a.set(xlabel="Initial capital u", ylabel="Ruin probability ψ(u)  (log scale)", ylim=(1e-7, 1.5))
    a.set_title("Exponential claims: simulation vs. closed form")
    a.legend(loc="lower left")

    for est, col, mk, lab in [(pk, AQUA, "s", "Crude MC"), (is_, ORANGE, "o", "Importance sampling")]:
        rel = np.abs(est.psi - exact) / exact
        ok = est.psi > 0
        b.semilogy(est.u[ok], est.relative_error[ok], mk + "-", color=col, mec="white", mew=1.0,
                   label=f"{lab}: standard error / ψ")
        b.semilogy(est.u[ok], rel[ok].clip(1e-6), mk, color=col, alpha=0.35, ms=4)
    b.plot([], [], "o", color=INK2, alpha=0.35, ms=4, label="Actual |error| / ψ vs. exact")
    b.set(xlabel="Initial capital u", ylabel="Relative error  (log scale)")
    b.set_title("Crude MC degrades in the tail; IS does not")
    b.legend(loc="upper left")
    save(fig, "fig2_exponential_benchmark")
    return dict(R=R, pk=pk, is_=is_, exact=exact, t_pk=t_pk, t_is=t_is)


# ---------------------------------------------------------------------------
LIGHT_CASES = [
    ("Gamma, shape 0.5 (CV 1.41)", Gamma(0.5, 1.0), BLUE),
    ("Exponential (CV 1)", Exponential(1.0), ORANGE),
    ("Gamma, shape 3 (CV 0.58)", Gamma(3.0, 1.0), AQUA),
]


def fig3_light_tails(rng, n_is):
    u = np.linspace(0, 80, 41)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    rows = []
    for label, claims, col in LIGHT_CASES:
        model = CramerLundberg.from_loading(LAM, claims, THETA)
        R = adjustment_coefficient(model)
        C = cramer_constant(model, R)
        est = importance_sampling(model, u, n_is, rng, R)
        a.semilogy(u, lundberg_bound(u, R), "--", color=col, lw=1.2)
        a.semilogy(u, est.psi, "o-", color=col, mec="white", mew=1.0, ms=4.5, label=label)
        b.plot(u, est.psi / lundberg_bound(u, R), "o-", color=col, mec="white", mew=1.0, ms=4.5,
               label=label)
        b.hlines(C, 0, u[-1], color=col, ls=":", lw=1.2)
        b.annotate(f"C = {C:.3f}", (u[-1], C), xytext=(8, 0), textcoords="offset points",
                   va="center", fontsize=8.5, color=INK2)
        # Capital needed for a 1-in-200 ruin probability
        u_fine = np.linspace(0, 200, 2001)
        est_fine = importance_sampling(model, u_fine, n_is, rng, R)
        u_sim = float(np.interp(-np.log(TARGET), -np.log(est_fine.psi), u_fine))
        rows.append(dict(case=label, R=R, C=C, u_bound=capital_for_target(R, TARGET),
                         u_cl=capital_for_target(R, TARGET, C), u_sim=u_sim,
                         psi20=float(np.interp(20, u, est.psi)), bound20=float(lundberg_bound(20, R))))
    a.plot([], [], "--", color=INK2, lw=1.2, label=r"Dashed: Lundberg bound $e^{-Ru}$")
    a.set(xlabel="Initial capital u", ylabel="ψ(u)  (log scale)", ylim=(1e-8, 1.5))
    a.set_title(f"Same mean claim, same θ = {THETA:g}: variability drives ruin")
    a.legend(loc="lower left")
    b.set(xlabel="Initial capital u", ylabel=r"$\psi(u)\,/\,e^{-Ru}$", ylim=(0.78, 0.88))
    b.set_title("The bound is sharp in its exponent, off by the constant C")
    b.legend(loc="lower right", title="Dotted: Cramér constant C", title_fontsize=8.5)
    b.set_xlim(0, 92)
    fig.text(0.5, -0.03, f"ψ(u) estimated by importance sampling, n = {n_is:,} per case.",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, "fig3_light_tails")
    return rows


# ---------------------------------------------------------------------------
def fig4_heavy_tails(rng, n_pk, n_is, retention=5.0):
    gross = CramerLundberg.from_loading(LAM, Pareto(2.5, 1.0), THETA)
    naive = CramerLundberg.from_loading(LAM, Exponential(1.0), THETA)
    net = excess_of_loss(gross, retention, XI)
    R_naive, R_net = adjustment_coefficient(naive), adjustment_coefficient(net)
    u = np.linspace(0, 100, 51)
    uu = np.linspace(0.5, 100, 400)

    pk = pollaczek_khinchine(gross, u, n_pk, rng)
    is_net = importance_sampling(net, u, n_is, rng, R_net)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ci_band(ax, pk, BLUE, f"Pareto(α = 2.5) claims, gross — crude MC, n = {n_pk:,}", marker="o", every=2)
    ax.semilogy(uu, subexponential_approx(gross, uu), color=BLUE, lw=1.2, ls="-.",
                label=r"Heavy-tail asymptotic  $\frac{1}{\theta\mu}\int_u^\infty \bar F(x)\,dx$")
    ax.semilogy(uu, exact_ruin_exponential(naive, uu), color=ORANGE, lw=1.6,
                label="Exponential claims with the same mean (exact)")
    ax.semilogy(uu, lundberg_bound(uu, R_naive), "--", color=ORANGE, lw=1.2,
                label="… and its Lundberg bound")
    ci_band(ax, is_net, AQUA, f"Pareto, net of XL above M = {retention:g} — IS, n = {n_is:,}",
            marker="s", every=2)
    ax.semilogy(uu, lundberg_bound(uu, R_net), "--", color=AQUA, lw=1.2,
                label=f"… and its Lundberg bound (R = {R_net:.3f})")
    ax.set(xlabel="Initial capital u", ylabel="ψ(u)  (log scale)", ylim=(1e-8, 1.5), xlim=(0, 100))
    ax.set_title("Heavy tails break Lundberg; excess-of-loss restores it")
    ax.legend(loc="lower left", fontsize=8.5)
    save(fig, "fig4_heavy_tails")

    psi_g = float(np.interp(50, u, pk.psi))
    return dict(
        psi50_gross=psi_g, psi50_naive=float(exact_ruin_exponential(naive, 50)),
        psi50_net=float(np.interp(50, u, is_net.psi)), R_net=R_net,
        theta_net=net.theta, xl_premium=reinsurance_premium(gross, net), retention=retention,
    )


# ---------------------------------------------------------------------------
def optimise_retention(gross, treaty, lo, hi):
    def neg_R(x):
        try:
            return -adjustment_coefficient(treaty(gross, x, XI))
        except ValueError:
            return 0.0
    res = optimize.minimize_scalar(neg_R, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
    return res.x, -res.fun


def fig5_reinsurance(rng, n_is):
    gross = CramerLundberg.from_loading(LAM, Exponential(1.0), THETA)
    R_gross = adjustment_coefficient(gross)

    # Smallest retentions that keep the net position profitable
    a_min = (XI - THETA) / XI  # quota share
    M_min = np.log(XI / THETA) if XI > THETA else 0.0  # XL, exponential claims: theta > xi e^{-M}

    curves = {}
    for name, treaty, grid in [
        ("Quota share", quota_share, np.linspace(a_min + 1e-3, 1.0, 300)),
        ("Excess of loss", excess_of_loss, np.linspace(M_min + 1e-3, 8.0, 300)),
    ]:
        prem, Rs = [], []
        for x in grid:
            net = treaty(gross, x, XI)
            prem.append(reinsurance_premium(gross, net) / gross.c)
            Rs.append(adjustment_coefficient(net))
        curves[name] = (grid, np.array(prem), np.array(Rs))

    a_opt, R_qs = optimise_retention(gross, quota_share, a_min + 1e-6, 1.0)
    M_opt, R_xl = optimise_retention(gross, excess_of_loss, M_min + 1e-6, 30.0)
    qs, xl = quota_share(gross, a_opt, XI), excess_of_loss(gross, M_opt, XI)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1))
    for (name, (grid, prem, Rs)), col in zip(curves.items(), [ORANGE, AQUA]):
        a.plot(prem * 100, Rs, color=col, label=name)
    a.axhline(R_gross, color=BLUE, ls="--", lw=1.2, label="No reinsurance")
    for net, R_opt, col, txt in [(qs, R_qs, ORANGE, f"a* = {a_opt:.2f}"), (xl, R_xl, AQUA, f"M* = {M_opt:.2f}")]:
        p = reinsurance_premium(gross, net) / gross.c * 100
        a.plot(p, R_opt, "o", color=col, ms=8, mec="white", mew=1.5, zorder=5)
        a.annotate(txt, (p, R_opt), xytext=(0, 9), textcoords="offset points", ha="center",
                   fontsize=8.5, color=INK2)
    a.set(xlabel="Reinsurance premium paid (% of gross premium)", ylabel="Adjustment coefficient R")
    a.set_ylim(0, a.get_ylim()[1] * 1.08)
    a.set_title(f"Ceding risk at loading ξ = {XI:g} > θ = {THETA:g}")
    a.legend(loc="lower center")

    u = np.linspace(0, 60, 31)
    for net, R, col, mk, name in [
        (gross, R_gross, BLUE, "o", "No reinsurance"),
        (qs, R_qs, ORANGE, "s", f"Optimal quota share (retain {a_opt:.0%})"),
        (xl, R_xl, AQUA, "D", f"Optimal XL (retention {M_opt:.2f})"),
    ]:
        est = importance_sampling(net, u, n_is, rng, R)
        b.semilogy(u, lundberg_bound(u, R), "--", color=col, lw=1.2)
        b.semilogy(u, est.psi, mk, color=col, mec="white", mew=1.0, ms=5, label=name)
    b.plot([], [], "--", color=INK2, lw=1.2, label="Dashed: Lundberg bounds")
    b.set(xlabel="Initial capital u", ylabel="ψ(u)  (log scale)")
    b.set_title("Maximising R minimises long-run ruin")
    b.legend(loc="lower left")
    fig.text(0.5, -0.03, f"Exponential gross claims. Markers: importance sampling, n = {n_is:,}.",
             ha="center", fontsize=8.5, color=INK2)
    save(fig, "fig5_reinsurance")

    def cap(net, R):
        u_fine = np.linspace(0, 120, 1201)
        est = importance_sampling(net, u_fine, n_is, rng, R)
        return float(np.interp(-np.log(TARGET), -np.log(est.psi), u_fine))

    return [
        dict(treaty="None", param="–", prem=0.0, R=R_gross, theta=gross.theta, u_sim=cap(gross, R_gross)),
        dict(treaty="Quota share", param=f"a* = {a_opt:.3f}", prem=reinsurance_premium(gross, qs) / gross.c,
             R=R_qs, theta=qs.theta, u_sim=cap(qs, R_qs)),
        dict(treaty="Excess of loss", param=f"M* = {M_opt:.3f}", prem=reinsurance_premium(gross, xl) / gross.c,
             R=R_xl, theta=xl.theta, u_sim=cap(xl, R_xl)),
    ]


# ---------------------------------------------------------------------------
def write_summary(f2, rows3, f4, rows5):
    RES.mkdir(exist_ok=True)
    L = ["# Results\n", f"Base portfolio: λ = {LAM:g}, E[X] = 1, θ = {THETA:g}; reinsurer loading ξ = {XI:g}; "
         f"target ruin probability {TARGET:.1%} (1-in-200).\n"]

    L += ["## 1. Exponential claims: estimator accuracy\n",
          "| u | exact ψ(u) | Lundberg bound | crude MC (± s.e.) | IS (± s.e.) |",
          "|---:|---:|---:|---:|---:|"]
    for uv in [0, 10, 20, 40, 60, 80]:
        i = int(np.argmin(np.abs(f2["pk"].u - uv)))
        pk, is_ = f2["pk"], f2["is_"]
        L.append(f"| {uv} | {f2['exact'][i]:.3e} | {np.exp(-f2['R'] * uv):.3e} | "
                 f"{pk.psi[i]:.3e} ± {pk.se[i]:.1e} | {is_.psi[i]:.3e} ± {is_.se[i]:.1e} |")
    L.append(f"\nRuntime over the whole u-grid: crude MC {f2['t_pk']:.2f}s (n = {f2['pk'].n:,}), "
             f"IS {f2['t_is']:.2f}s (n = {f2['is_'].n:,}).\n")

    L += ["## 2. Light-tailed claims: Lundberg bound vs. simulation\n",
          "| Claims | R | C | ψ(20) simulated | e^{−20R} | u for ψ = 0.5%: bound | Cramér–Lundberg approx. | simulated |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows3:
        L.append(f"| {r['case']} | {r['R']:.4f} | {r['C']:.3f} | {r['psi20']:.3e} | {r['bound20']:.3e} | "
                 f"{r['u_bound']:.1f} | {r['u_cl']:.1f} | {r['u_sim']:.1f} |")

    L += ["\n## 3. Heavy-tailed claims at u = 50\n",
          "| Portfolio | ψ(50) |", "|---|---:|",
          f"| Pareto(α = 2.5) gross | {f4['psi50_gross']:.3e} |",
          f"| Exponential, same mean | {f4['psi50_naive']:.3e} |",
          f"| Pareto net of XL (M = {f4['retention']:g}; costs {f4['xl_premium']:.3f} per unit time, "
          f"net θ = {f4['theta_net']:.3f}, R = {f4['R_net']:.4f}) | {f4['psi50_net']:.3e} |"]

    L += ["\n## 4. Optimal reinsurance (exponential gross claims)\n",
          "| Treaty | Optimal retention | Premium ceded (% of gross) | Net θ | R | u for ψ = 0.5% |",
          "|---|---|---:|---:|---:|---:|"]
    for r in rows5:
        L.append(f"| {r['treaty']} | {r['param']} | {r['prem']:.1%} | {r['theta']:.3f} | {r['R']:.4f} | {r['u_sim']:.1f} |")

    (RES / "summary.md").write_text("\n".join(L) + "\n")
    print("  wrote results/summary.md")
    print("\n" + "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    k = 10 if args.quick else 1
    rng = np.random.default_rng(args.seed)

    print("Figure 1: paths and finite horizon")
    fig1_paths_and_horizon(rng, 20_000 // k)
    print("Figure 2: exponential benchmark")
    f2 = fig2_exponential_benchmark(rng, 1_000_000 // k, 20_000 // k)
    print("Figure 3: light tails")
    rows3 = fig3_light_tails(rng, 20_000 // k)
    print("Figure 4: heavy tails")
    f4 = fig4_heavy_tails(rng, 1_000_000 // k, 20_000 // k)
    print("Figure 5: reinsurance")
    rows5 = fig5_reinsurance(rng, 20_000 // k)
    write_summary(f2, rows3, f4, rows5)


if __name__ == "__main__":
    main()

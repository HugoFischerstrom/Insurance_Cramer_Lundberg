# Ruin probabilities in the Cramér–Lundberg model: simulation vs. classical bounds

How much capital does an insurer need so that it is very unlikely ever to go bankrupt? How much does reinsurance help? This project answers both questions in the classical collective risk model. It estimates ruin probabilities by Monte Carlo simulation and compares them against the analytical results of ruin theory: the **Lundberg inequality**, the **Cramér–Lundberg approximation**, and, for heavy-tailed claims, the **subexponential asymptotic**. It then uses the same tools to **optimise quota-share and excess-of-loss reinsurance**.

**Part 2** asks a different question: how much of its surplus should an insurer pay out as dividends? It trains a **Q-learning** agent from simulated experience alone and benchmarks it against exact dynamic programming and **Gerber's optimal barrier** formula.

Everything is implemented from scratch in NumPy/SciPy and checked against closed-form results by a test suite.

**New to insurance?** [docs/theory.pdf](docs/theory.pdf) is a self-contained 22-page note that explains the insurance ideas from scratch and derives the theory behind every result here, including the dividends part.

## The model

The insurer's surplus is

```
U(t) = u + c·t − (X₁ + X₂ + … + X_N(t))
```

where:
- u is the initial capital;
- claims arrive as a Poisson process N(t) with rate λ;
- claim sizes Xᵢ are iid with mean μ;
- premiums are charged at rate c = (1 + θ)·λ·μ, where θ is the safety loading.

The **probability of ruin** is ψ(u) = P(U(t) < 0 for some t ≥ 0).

When the claims have a moment generating function M_X(r) = E[e^(rX)], the **adjustment coefficient** R is the positive root of the Lundberg equation

```
λ·(M_X(r) − 1) = c·r
```

Classical theory then gives:

```
Lundberg inequality             ψ(u) ≤ e^(−R·u)                 for every u ≥ 0

Cramér–Lundberg approximation   ψ(u) ≈ C·e^(−R·u)               as u → ∞
                                where C = (c − λμ) / (λ·M_X′(R) − c)

Exponential claims (exact)      ψ(u) = 1/(1+θ) · exp(−θ·u / ((1+θ)·μ))

Heavy-tailed claims             ψ(u) ≈ 1/(θμ) · ∫ᵤ^∞ P(X > x) dx   as u → ∞
(no R exists)                   (Embrechts–Veraverbeke)
```

## Three Monte Carlo estimators

| Estimator | Idea | Strength | Weakness |
|---|---|---|---|
| **Path simulation** | Simulate U(t) on [0, T]; ruin can only happen at claim times | Intuitive; gives the finite-horizon ψ(u, T), as an internal capital model would | Can't see the infinite horizon; blind to rare events |
| **Pollaczek–Khinchine** | The largest-ever excess of claims over premiums is a geometric sum of iid ladder heights, which follow the integrated-tail law, so ψ(u) = P(Y₁ + … + Y_N > u) | Exact infinite horizon, works for **any** claim law (heavy tails included), very fast | Crude MC: relative error grows like 1/√(n·ψ(u)) |
| **Importance sampling** (Siegmund) | Simulate under the Esscher-tilted measure Q, in which ruin is certain, and reweight: ψ(u) = E_Q[e^(−R·S_τ)], where S_τ is the claims-minus-premiums total at the moment of ruin | **Bounded relative error** however small ψ(u) is | Needs R, so light tails only |

Each estimator gets the whole curve u ↦ ψ(u) from one batch of simulated paths. For importance sampling this uses the fact that the first passage over level u is the first record of the claims-minus-premiums process above u.

## Results

Units: the claim rate is λ = 1 and the mean gross claim is μ = 1, so u = 20 means "capital equal to 20 average claims". Unless stated otherwise, the loading is θ = 0.2 and the reinsurer's loading is ξ = 0.3. Full tables are in [results/summary.md](results/summary.md).

### 1. Surplus paths and the time horizon

![Surplus paths and finite-horizon ruin](figures/fig1_paths_and_horizon.png)

With small capital, ruin tends to happen early. The finite-horizon probability ψ(u, T) rises towards ψ(u) as T grows. The larger u is, the longer that takes: ruin from a well-capitalised position is a slow drift, not a single shock.

### 2. Validating the estimators against the closed form

![Exponential claims benchmark](figures/fig2_exponential_benchmark.png)

| u | exact ψ(u) | crude MC, n = 10⁶ | importance sampling, n = 2×10⁴ |
|---:|---:|---:|---:|
| 20 | 2.973e-2 | 2.974e-2 ± 1.7e-4 | 2.969e-2 ± 3.6e-5 |
| 60 | 3.783e-5 | 3.30e-5 ± 5.7e-6 | 3.785e-5 ± 4.5e-8 |
| 80 | 1.350e-6 | 0 (no ruins observed) | 1.346e-6 ± 1.6e-9 |

Importance sampling uses **50× fewer paths** and still holds a relative error of about 0.1% at every level of u. Crude MC's relative error grows exponentially with u, and it observes no ruins at all beyond about u = 75.

### 3. How sharp is the Lundberg bound?

![Light-tailed claims](figures/fig3_light_tails.png)

The three claim distributions have the same mean and the same loading but differ in variability. Two findings:

- **The exponent is exactly right.** ψ(u) / e^(−R·u) settles almost at once to the Cramér constant C (right panel). So the bound overstates ruin only by the constant factor 1/C ≈ 1.2.
- **In capital terms, the bound is a cheap safety margin.** The capital needed for a 1-in-200 ruin probability:

| Claims | R | u from Lundberg bound | u from Cramér–Lundberg | u simulated |
|---|---:|---:|---:|---:|
| Gamma, shape 0.5 (CV 1.41) | 0.109 | 48.7 | 46.8 | 46.8 |
| Exponential (CV 1) | 0.167 | 31.8 | 30.7 | 30.7 |
| Gamma, shape 3 (CV 0.58) | 0.258 | 20.6 | 20.0 | 20.0 |

The bound's overshoot is ln(1/C)/R, i.e. 3–4% extra capital here. Claim **variability** matters far more: at the same mean, going from CV 0.58 to CV 1.41 more than doubles the capital needed.

### 4. Heavy tails break Lundberg; excess-of-loss restores it

![Heavy-tailed claims](figures/fig4_heavy_tails.png)

Pareto claims (α = 2.5, same mean of 1) have no moment generating function, so there is no adjustment coefficient and no Lundberg bound. Ruin then decays **polynomially**, not exponentially:

| Portfolio | ψ(50) |
|---|---:|
| Pareto gross | 5.6e-2 |
| Exponential claims with the same mean | 2.0e-4 |
| Pareto, net of an XL treaty above M = 5 | 7.7e-4 |

Calibrating a light-tailed model to the mean understates ruin at u = 50 by a factor of **about 280**. An excess-of-loss treaty with retention 5 costs 12% of the gross premium. Capping claims makes their moment generating function finite again, so a Lundberg bound applies to the net position and ruin drops 70-fold. In the language of ruin theory, this is why catastrophe and large-loss covers are bought.

The first-order heavy-tail asymptotic has the right shape but converges slowly. At u = 100 it is still about 40% below the simulated value, because several moderate ladder heights together push the sum past u. The Pollaczek–Khinchine estimator needs no such approximation.

### 5. Optimal reinsurance

![Reinsurance optimisation](figures/fig5_reinsurance.png)

The reinsurer charges a higher loading (ξ = 0.3) than the cedant (θ = 0.2), so ceding risk always costs expected profit. The question is which treaty buys the most security per unit of premium. The left panel plots R against the reinsurance premium paid:

| Treaty | Optimal retention | Premium ceded | Net loading | R | Capital for ψ = 0.5% |
|---|---|---:|---:|---:|---:|
| None | – | 0% | 0.200 | 0.167 | 30.7 |
| Quota share | keep 62.6% | 40.6% | 0.140 | 0.197 | 26.3 |
| Excess of loss | M* = 0.83 | 47.1% | 0.123 | 0.315 | 16.5 |

- **For every level of reinsurance spend, excess-of-loss gives a larger R than quota share.** This is the expected-value-principle optimality result of Hesselager (1990): XL removes exactly the large claims that drive ruin, while quota share pays to cede the small ones too.
- The simulated ruin curves (right panel) confirm that a larger R means lower ruin at every capital level, with each Lundberg bound tight in slope.
- **Caveat:** maximising R ignores profitability. At the R-optimal XL retention the net loading falls from 20% to 12%. A real cedant would trade expected profit against capital, for example by maximising return on the capital needed for a 1-in-200 standard.

## Part 2: Learning optimal dividends with Q-learning

### The question

An insurer that pays dividends too early is more likely to be ruined, and ruin ends all future dividends. An insurer that hoards capital makes its shareholders wait. The classical dividend problem (de Finetti, 1957) asks for the policy that maximises the **expected discounted dividends paid before ruin**, with discount rate δ.

For exponential claims the answer is known in closed form (Gerber, 1969). It is a **barrier strategy**: keep everything while the surplus is below a level b*, and pay out anything above it.

```
r₁ > 0 > r₂   are the roots of   c·r² + (c/μ − λ − δ)·r − δ/μ = 0
g(x)  = (r₁ + 1/μ)·e^(r₁x) − (r₂ + 1/μ)·e^(r₂x)
V(x)  = g(x) / g′(b*)                                 for x ≤ b*
b*    = ln[ r₂²(r₂ + 1/μ) / (r₁²(r₁ + 1/μ)) ] / (r₁ − r₂)
```

That gives a ground truth to test a reinforcement-learning agent against.

### Approach: three layers of benchmark

| Layer | Method | Knows the model? | What the gap to the layer above measures |
|---|---|---|---|
| Gerber's barrier | closed-form formula (checked by simulation) | yes | — |
| Dynamic programming | value iteration on a discretised version | yes | discretisation error |
| Q-learning | learns from simulated transitions only | **no** | learning error |

Comparing Q-learning only with Gerber's formula would mix up two different errors. The middle layer separates them.

### The discretised problem (an MDP)

```
Each period (length dt = h/c), the insurer:
  1. earns one unit of premium, h
  2. decides:  keep it  (action 0)   or   pay it out as a dividend  (action 1, reward h)
  3. pays the period's claims: a Poisson(λ·dt) number of exponential claims
  4. is ruined if the surplus is now negative (no more dividends, ever)

State = surplus on a grid of step h.  Discount per period: γ = e^(−δ·dt).
```

Why only two actions? For any starting surplus up to b*, Gerber's optimal strategy does exactly this: keep premiums until the surplus reaches b*, then pay them out as they arrive. The best policy is therefore a threshold, and as h → 0 it becomes Gerber's barrier.

Q-learning keeps a table Q(x, a) of "how good is action a in state x". After each simulated period it moves Q(x, a) a little towards *reward + γ · max Q(next state)*. It never sees the transition probabilities.

Parameters: λ = 1, mean claim μ = 1, premium rate c = 2, δ = 0.1, so b* = 4.21. A loading this high (θ = 100%) makes the dividend decision matter: paying everything out at once would lose about half the value. With Part 1's θ = 20%, the value is so flat in the policy that a noisy learner cannot tell good choices from bad ones.

### Results

![Learned vs. exact dividend policy](figures/fig6_dividend_policy.png)

![Learning curve and grid convergence](figures/fig7_dividend_learning.png)

Q-learning on a grid of step h = 0.2 (36 states), 10 million simulated periods per run, five random seeds:

| | Learned barrier | Keeps everything below DP barrier | Mean regret | Worst-state regret |
|---|---:|:---:|---:|---:|
| Range over 5 seeds | 3.8 – 4.8 (DP: 4.0) | 5 / 5 | 0.09% – 1.4% | 0.5% – 2.6% |

Regret is the share of the optimal value lost by following the learned policy, computed exactly by policy evaluation. Gerber's formula agrees with direct simulation of the barrier strategy to within two standard errors at every tested surplus level. DP's barrier converges to b* as the grid is refined: 3.5 at h = 0.5, then 4.0, 4.1, 4.15, and 4.175 at h = 0.025. Full tables are in [results/dividends.md](results/dividends.md).

### What this taught me (interview talking points)

1. **The barrier is weakly identified, but the value is not.** At b* the insurer is exactly indifferent between paying and keeping the marginal unit (V′(b*) = 1). So missing the barrier by 0.5 costs less than 1% of value. Judge a learner by regret, not by how close its barrier is.
2. **Deciding often makes learning hard.** With a short period, "pay now" and "pay next period" differ by one period's discounting, which is smaller than the learner's noise. An early version with many actions per short period failed for this reason; Q-values collapse together as the time step shrinks (Tallec et al., 2019). Two actions per period gave the learner enough data per decision.
3. **One wrong decision can act as a barrier.** With these two actions, the lowest surplus at which the policy pays becomes an effective barrier: once the surplus reaches it, every premium is paid straight out. A single noisy "pay" at x = 1.6, with every other decision optimal, costs 8% of the value on average, and 17% for insurers starting below that level. That is why the learning curve is jumpy before it settles.
4. **Step sizes and starting values interact.** Q starts at zero, and "pay" earns its reward immediately while "keep" pays off only through future values. If the step size shrinks too fast (α = 1/n^0.8), the learner locks in that early bias and pays almost immediately. α = 1/n^0.6 learns slowly enough to correct it.
5. **Model-free learning is data-hungry.** 10 million periods of 0.1 years is a million years of experience. RL is a tool for a *simulator*, not a substitute for one.

## Project layout

```
ruin/
  claims.py       claim laws (Exponential, Gamma, Pareto) + Scaled / Capped reinsurance wrappers
  model.py        CramerLundberg surplus model, quota_share(), excess_of_loss()
  theory.py       adjustment coefficient, Lundberg bound, Cramér–Lundberg & heavy-tail asymptotics
  simulation.py   path simulation, Pollaczek–Khinchine MC, importance sampling
  dividends.py    Gerber's barrier formula + simulation check (Part 2)
rl/
  dividend_mdp.py         the dividend problem as a two-action MDP on a grid
  dynamic_programming.py  value iteration, policy evaluation
  q_learning.py           tabular Q-learning
experiments/
  run_all.py      Part 1: reproduces every figure and table (~10 s)
  dividends.py    Part 2: Q-learning vs. DP vs. Gerber (~3 min)
tests/
  test_ruin.py       28 tests against closed forms and cross-checks between estimators
  test_dividends.py  10 tests: Gerber's formula, the MDP, DP convergence, Q-learning
docs/
  theory.tex/.pdf  companion note on the theory (rebuild: cd docs && pdflatex theory.tex, run twice)
```

## Running it

```bash
pip install -r requirements.txt
python experiments/run_all.py          # Part 1: writes figures/ and results/summary.md
python experiments/dividends.py        # Part 2: writes figures/ and results/dividends.md
python -m pytest                       # runs the test suite
```

Quick example:

```python
import numpy as np
from ruin import CramerLundberg, Gamma, adjustment_coefficient, importance_sampling, lundberg_bound

model = CramerLundberg.from_loading(lam=1.0, claims=Gamma(shape=0.5, mean=1.0), theta=0.2)
R = adjustment_coefficient(model)
est = importance_sampling(model, u=[10, 30, 50], n=20_000, rng=np.random.default_rng(0))
print(R, est.psi, lundberg_bound(est.u, R))
```

## Possible extensions

- Ruin under investment income or a stochastic interest rate.
- Dividends with non-exponential claims (e.g. Erlang-2), where the optimum can be a *band* strategy rather than a barrier (Azcue & Muler, 2005). The DP and Q-learning code carry over unchanged; only the benchmark is lost.
- A faster, more stable learner: averaging the Q table over training, or learning the value of the post-dividend surplus directly.
- Optimising reinsurance for profit subject to a ruin constraint, rather than maximising R.
- Fitting the claim distribution to real data (e.g. Danish fire losses) and comparing a light-tailed fit with a heavy-tailed one.
- Diffusion-perturbed surplus (Dufresne–Gerber).

## References

- Asmussen, S. & Albrecher, H. (2010). *Ruin Probabilities*, 2nd ed. World Scientific.
- Azcue, P. & Muler, N. (2005). Optimal reinsurance and dividend distribution policies in the Cramér–Lundberg model. *Mathematical Finance* 15(2).
- de Finetti, B. (1957). Su un'impostazione alternativa della teoria collettiva del rischio. *Transactions of the XV International Congress of Actuaries*.
- Embrechts, P. & Veraverbeke, N. (1982). Estimates for the probability of ruin with special emphasis on the possibility of large claims. *Insurance: Mathematics and Economics* 1(1).
- Embrechts, P., Klüppelberg, C. & Mikosch, T. (1997). *Modelling Extremal Events for Insurance and Finance*. Springer.
- Gerber, H. U. (1969). Entscheidungskriterien für den zusammengesetzten Poisson-Prozess. *Mitteilungen der Vereinigung Schweizerischer Versicherungsmathematiker* 69.
- Hesselager, O. (1990). Some results on optimal reinsurance in terms of the adjustment coefficient. *Scandinavian Actuarial Journal*.
- Siegmund, D. (1976). Importance sampling in the Monte Carlo study of sequential tests. *Annals of Statistics* 4(4).
- Tallec, C., Blier, L. & Ollivier, Y. (2019). Making deep Q-learning methods robust to time discretization. *ICML*.
- Waters, H. R. (1983). Some mathematical aspects of reinsurance. *Insurance: Mathematics and Economics* 2(1).
- Watkins, C. J. C. H. & Dayan, P. (1992). Q-learning. *Machine Learning* 8.

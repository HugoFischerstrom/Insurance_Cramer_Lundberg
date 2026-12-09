# Results

Base portfolio: λ = 1, E[X] = 1, θ = 0.2; reinsurer loading ξ = 0.3; target ruin probability 0.5% (1-in-200).

## 1. Exponential claims: estimator accuracy

| u | exact ψ(u) | Lundberg bound | crude MC (± s.e.) | IS (± s.e.) |
|---:|---:|---:|---:|---:|
| 0 | 8.333e-01 | 1.000e+00 | 8.337e-01 ± 3.7e-04 | 8.357e-01 ± 9.9e-04 |
| 10 | 1.574e-01 | 1.889e-01 | 1.572e-01 ± 3.6e-04 | 1.571e-01 ± 1.9e-04 |
| 20 | 2.973e-02 | 3.567e-02 | 2.974e-02 ± 1.7e-04 | 2.969e-02 ± 3.6e-05 |
| 40 | 1.061e-03 | 1.273e-03 | 1.008e-03 ± 3.2e-05 | 1.060e-03 ± 1.3e-06 |
| 60 | 3.783e-05 | 4.540e-05 | 3.300e-05 ± 5.7e-06 | 3.785e-05 ± 4.5e-08 |
| 80 | 1.350e-06 | 1.620e-06 | 0.000e+00 ± 0.0e+00 | 1.346e-06 ± 1.6e-09 |

Runtime over the whole u-grid: crude MC 0.08s (n = 1,000,000), IS 0.19s (n = 20,000).

## 2. Light-tailed claims: Lundberg bound vs. simulation

| Claims | R | C | ψ(20) simulated | e^{−20R} | u for ψ = 0.5%: bound | Cramér–Lundberg approx. | simulated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gamma, shape 0.5 (CV 1.41) | 0.1089 | 0.815 | 9.232e-02 | 1.133e-01 | 48.7 | 46.8 | 46.8 |
| Exponential (CV 1) | 0.1667 | 0.833 | 2.972e-02 | 3.567e-02 | 31.8 | 30.7 | 30.7 |
| Gamma, shape 3 (CV 0.58) | 0.2577 | 0.861 | 4.973e-03 | 5.776e-03 | 20.6 | 20.0 | 20.0 |

## 3. Heavy-tailed claims at u = 50

| Portfolio | ψ(50) |
|---|---:|
| Pareto(α = 2.5) gross | 5.641e-02 |
| Exponential, same mean | 2.003e-04 |
| Pareto net of XL (M = 5; costs 0.144 per unit time, net θ = 0.188, R = 0.1400) | 7.718e-04 |

## 4. Optimal reinsurance (exponential gross claims)

| Treaty | Optimal retention | Premium ceded (% of gross) | Net θ | R | u for ψ = 0.5% |
|---|---|---:|---:|---:|---:|
| None | – | 0.0% | 0.200 | 0.1667 | 30.7 |
| Quota share | a* = 0.626 | 40.6% | 0.140 | 0.1965 | 26.3 |
| Excess of loss | M* = 0.832 | 47.1% | 0.123 | 0.3153 | 16.5 |

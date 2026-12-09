# Optimal dividends: results

Model: λ = 1, mean claim = 1, c = 2, δ = 0.1. Gerber's optimal barrier b* = 4.214.

## 1. Gerber's formula vs. simulation

| x | formula V(x; b*) | simulated (± s.e.) |
|---:|---:|---:|
| 0 | 3.6500 | 3.6343 ± 0.0091 |
| 1 | 5.3594 | 5.3653 ± 0.0094 |
| 2 | 6.6660 | 6.6656 ± 0.0092 |
| 3 | 7.7687 | 7.7538 ± 0.0090 |
| 4 | 8.7858 | 8.7876 ± 0.0089 |

## 2. Dynamic programming on the grid, as the grid gets finer

| h | γ per period | DP barrier | max gap to Gerber's V on [0, b*] |
|---:|---:|---:|---:|
| 0.5 | 0.9753 | 3.500 | 19.04% |
| 0.4 | 0.9802 | 3.600 | 15.99% |
| 0.25 | 0.9876 | 4.000 | 10.70% |
| 0.2 | 0.9900 | 4.000 | 8.72% |
| 0.1 | 0.9950 | 4.100 | 4.54% |
| 0.05 | 0.9975 | 4.150 | 2.31% |
| 0.025 | 0.9988 | 4.175 | 1.17% |

## 3. Q-learning (h = 0.2, 36 states, 10,000,000 steps per run; DP barrier = 4.00)

| seed | learned barrier | keeps everywhere below DP barrier | mean regret | max regret | runtime |
|---:|---:|:---:|---:|---:|---:|
| 0 | 3.80 | yes | 0.18% | 0.68% | 30s |
| 1 | 4.00 | yes | 0.09% | 0.56% | 30s |
| 2 | 4.20 | yes | 0.15% | 0.53% | 30s |
| 3 | 4.20 | yes | 0.71% | 2.55% | 30s |
| 4 | 4.80 | yes | 1.44% | 1.79% | 30s |

Regret = (optimal value − value of the learned policy) / optimal value, per starting state.

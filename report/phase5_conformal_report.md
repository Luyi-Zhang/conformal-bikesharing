# Phase 5: independently implemented CQR

The source implementation uses NumPy and an exact decimal rank calculation. Its small-sample rules, ties, negative thresholds, support intersection, empty/full sets and release ordering are tested. The rank simulation uses a fixed interval `[-1,1]`, independent normal targets and one new target per independently generated calibration sample. This tests the actual score-to-set inversion as well as the rank.

| n | Independent repetitions | Exact continuous-score rank coverage | Observed coverage | Approximate 95% Monte Carlo interval |
|---:|---:|---:|---:|---:|
| 8 | 5,000 | 100.00% (full support) | 100.00% | 100.00–100.00% |
| 9 | 5,000 | 90.00% | 90.40% | 89.58–91.22% |
| 24 | 5,000 | 92.00% | 91.54% | 90.77–92.31% |
| 100 | 5,000 | 90.10% | 90.52% | 89.71–91.33% |
| 24 | 50,000 | 92.00% | 91.844% | 91.604–92.084% |

The n=24 estimate in 5,000 runs is below exact rank coverage due to Monte Carlo variation; the larger check includes 92% in its uncertainty interval. These intervals describe independent Monte Carlo repetitions, not a confidence interval for a London time series. [Figure](../figures/conformal/rank_coverage.svg) and [machine report](../results/conformal/validation_report.json) are generated from replicate-level records. Exchangeability is deliberately absent from the shifted and dependent Phase 6 settings.

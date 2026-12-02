# Phase 7: retrospective London recorded-clock evaluation

The original raw and cleaned data hashes match the inherited records. A reconstructed frozen Phase 4 quantile booster and the actual Phase 3 point booster were fitted on development labels only. The quantile development OOF comparison reproduces the earlier reported width to two decimals (543.55) and yields interval score 738.73 versus 738.77 in the prior report, with a 0.05 percentage-point coverage difference. The original serialized Phase 4 package was inaccessible, so this is a documented reconstruction, not a byte-identical model check.

There are 3,290 structurally eligible formal calibration forecasts and 3,323 common test forecasts, or 29,907 method predictions. The score pool available by the first test origin includes all 3,290 calibration labels under the **assumed** immediate-release rule. Target-hour realized weather is excluded. The model is fixed throughout, but lag features and rolling scores can use past test outcomes after release. No test labels are used for fitting or window choice.

| Method | Coverage | Mean width (rentals) | Mean interval score |
|---|---:|---:|---:|
| Raw quantiles | 88.32% | 678.60 | 974.19 |
| Fixed residual conformal | 91.69% | 964.64 | 1505.95 |
| Fixed signed CQR | 91.63% | 709.90 | 975.02 |
| Expanding signed CQR | 91.33% | 704.32 | 974.20 |
| Rolling CQR W=24 | 92.51% | 811.23 | 988.79 |
| Rolling CQR W=72 | 90.34% | 743.66 | 987.44 |
| Rolling CQR W=168 (prespecified reference) | 90.67% | 718.38 | 978.92 |
| Rolling CQR W=336 | 90.04% | 703.09 | 974.43 |
| Rolling CQR W=720 | 89.77% | 694.88 | 974.98 |

All figures are on the common 3,323-target population, under the same reconstructed base endpoints. There were no empty, full, or unavailable sets. The longer 720-score window missed nominal coverage; the 24-score window was wider. A post-hoc winner is not selected. Two episodes meet the frozen rule of trailing 168 eligible observations with coverage below 85% for at least 24 endpoints; they are descriptive coverage deterioration, not proof of a distribution shift. See [method table](../results/empirical/method_comparison.csv), [monthly and hourly groups](../results/empirical/subgroup_metrics.csv), [coverage by window](../figures/empirical/04_coverage_by_window.svg), and [episode table](../results/empirical/coverage_episodes.csv).

The recorded-clock timestamps have unknown timezone/DST and interval-label semantics. Actual label-release latency is unknown. Earlier full-period EDA and a previous cloud test evaluation mean this is retrospective, not a pristine holdout. The observed historical coverage rates do not inherit exchangeable split-CQR finite-sample guarantees. The original Phase 4 serialized model remains the strongest remaining reproducibility limitation; numerical differences from the prior cloud empirical summary are retained as distinct results.

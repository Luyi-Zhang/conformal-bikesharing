# Phase 7: retrospective London recorded-clock evaluation

The original raw and cleaned data hashes match the inherited records. The original selected Phase 4 quantile booster and the Phase 3 point booster use development labels only. The original Phase 4 development OOF covers 88.88% with mean width 543.55 and interval score 738.77 on 1,952 keys. Three selected joblib SHA-256 hashes match its frozen manifest. A safe numeric JSON export reproduces sklearn predictions to better than 1e-9 on a 201-row comparison.

There are 3,290 structurally eligible formal calibration forecasts and 3,323 common test forecasts, or 29,907 method predictions. The score pool available by the first test origin includes all 3,290 calibration labels under the **assumed** immediate-release rule. Target-hour realized weather is excluded. The original selected quantile model is frozen throughout; lag features and rolling scores may use past test outcomes after release. No test labels are used for fitting or window choice.

| Method | Coverage | Mean width (rentals) | Mean interval score |
|---|---:|---:|---:|
| Raw quantiles | 88.35% | 673.41 | 966.35 |
| Fixed residual conformal | 91.69% | 964.64 | 1505.95 |
| Fixed signed CQR | 91.78% | 705.26 | 967.25 |
| Expanding signed CQR | 91.21% | 699.63 | 966.38 |
| Rolling CQR W=24 | 92.27% | 806.47 | 981.71 |
| Rolling CQR W=72 | 90.34% | 738.23 | 979.45 |
| Rolling CQR W=168 (prespecified reference) | 91.00% | 714.76 | 971.37 |
| Rolling CQR W=336 | 90.16% | 697.90 | 966.55 |
| Rolling CQR W=720 | 89.77% | 691.69 | 967.43 |

All figures use the common 3,323-target population and the recovered original Phase 4 booster endpoints. There were no empty, full or unavailable sets. The 720-score window fell slightly below nominal coverage; the 24-score window was wider. No post-hoc winner is selected. Two episodes meet the prespecified rule of trailing 168 eligible observations with coverage below 85% for at least 24 endpoints; they are descriptive, not proof of a distribution shift. See [method table](../results/empirical/method_comparison.csv), [subgroups](../results/empirical/subgroup_metrics.csv), [coverage by window](../figures/empirical/04_coverage_by_window.svg), and [episodes](../results/empirical/coverage_episodes.csv).

The recorded-clock timestamps have unknown timezone/DST and interval-label semantics. Actual label-release latency is unknown. Earlier full-period EDA and a previous cloud test evaluation mean this is retrospective, not a pristine holdout. The observed historical coverage rates do not inherit exchangeable split-CQR finite-sample guarantees. The original model has been recovered; minor differences from a previous cloud empirical summary can reflect implementation or protocol details and are not presented as new holdout evidence.

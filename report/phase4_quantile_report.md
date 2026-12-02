# Phase 4 — Conditional quantile regression on London bike-share demand

## Abstract

We fitted separate conditional quantiles at 0.05, 0.50 and 0.95 with linear quantile regression and quantile gradient boosting. Three chronological development folds share 1,952 eligible observations. The selected 200-stage, depth-3 booster had mean interval score **738.77**, mean width **543.55 rentals**, and empirical closed-interval coverage **88.88%**, versus **1088.71**, **773.91**, and **88.06%** for unpenalized linear quantile regression. The nominal interval is 90%, but these are **uncalibrated development validation** estimates reused for model selection, not independent test results or conformal coverage.

## Inputs, provenance and readiness

The previously uploaded `london_merged.csv` was retrieved from the user's project files; SHA-256 `db881c26314329377f81265480856f2fe4fb049fc1e79bd5f548813c99c4c446`. The cleaned table was recreated in this isolated working environment and its **exact bytes** matched the previously verified Phase 2 SHA-256 `9fb35a159e72cb10b8add109dee016063c8b222a953842c7572434624bc691a8`. The reconstructed split manifest and Phase 3 configuration also matched their previous hashes `365923a6f3efe869d458f85eca2c4fddf301ed00f5689f9e016afbd582d3578d` and `e45f2fc7c8c94ab9bc08db5ed5c5cf6d373c045198513f64cd4addd7945eaf1f`. This exact-match recovery was necessary because the earlier local project folder was not mounted in this environment; it does not modify that folder. The previous Phase 3 row-level predictions, fitted models and test logs were not available here, so a matched point-baseline comparison and full prior-output immutability check cannot be claimed.

There are 17,414 source rows. Development `[2015-01-04, 2016-03-17)` has 10,459 labels; formal calibration `[2016-03-17, 2016-08-10)` and test `[2016-08-10, 2017-01-04)` are reserved. Dates are **naive recorded-clock labels** in an unknown timezone. Phase 2 flagged 30 non-unit transitions and 130 apparently missing labels; physical elapsed hours and DST interpretation remain unresolved. Earlier EDA may have exposed reserved periods, so the later test is not necessarily pristine.

## Forecast contract and leakage controls

A provisional one-recorded-clock-step forecast for target `t` uses completed demand through `t−1` under the **unverified** immediate-release assumption. The source does not establish whether the timestamp denotes the beginning or end of the rental interval. The models reuse the Phase 3 feature vector: exact-key demand lags 1, 24, 168; a complete 24-label trailing mean; cyclic hour/weekday/month and weekend indicator. The current target or realized target-hour weather is excluded. In sequential validation, earlier observed validation counts may enter later forecasts as history, while all model parameters remain fixed for each fold. Missing historical keys cause an explicit ineligibility status, never a row-shift fallback or imputed target. `StandardScaler` is fitted only on training examples within each fold.

Three expanding-window folds each validate 28 days: `[2015-12-24, 2016-01-21)`, `[2016-01-21, 2016-02-18)`, `[2016-02-18, 2016-03-17)`. Eligible common counts are 672, 634 and 646. Fifty-six of 2,008 observed validation targets lack the complete predefined history. All candidates use the **same 1,952 keys** and are selected by pooled out-of-fold interval score. Each training prefix excludes labels at or after its first validation forecast origin. Configuration `configs/phase4_quantiles.json` was frozen before scores, SHA-256 `fa1f848598acace9886173be091f4198b6745fafd2d6a7f7d4021207dd6e801a`.

## Models and selection

The [derivation document](phase4_math_derivations.md) explains the generalized inverse conditional quantile, pinball optimality and subgradient, linear-program formulation, boosting update and interval-score identity. The linear family uses scikit-learn `QuantileRegressor(solver='highs')` with training-fold scaling and L1 slope penalties `0`, `0.001`, `0.01`, `0.1`. The booster uses `GradientBoostingRegressor(loss='quantile', alpha=tau, subsample=1, random_state=42, n_iter_no_change=None)`, with six predeclared stage/rate/depth/leaf combinations in the config. One candidate governs all three quantiles in each family. Exact ties prefer simpler/stable IDs, then the linear family. This run used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0 (machine manifest has exact versions).

Raw 0.05/0.50/0.95 predictions are saved. The predeclared scoring correction sorts each row's three values and then applies `max(0,q)`. It uses no outcomes. It removes crossing and enforces nonnegative demand support without rounding; corrected quantiles may no longer correspond to the original fitted level identities on a crossing row. The same correction is frozen for later inference.

## Common-population development results

Empirical coverage (PICP) includes equality with either endpoint. Width and scores are in rentals per recorded hour. Bias below is **prediction minus actual** for the corrected median; positive bias means overprediction. `IS` is the mean 90% interval score. These numbers reuse the tuning folds.

| Selected family | Config | n | Tail pinball (0.05 / 0.95) | Median pinball | Median MAE | PICP | Mean width | IS | Lower / upper miss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear | L1 α=0 | 1,952 | 21.52 / 32.92 | 86.76 | 173.53 | 88.06% | 773.91 | 1088.71 | 5.94% / 5.99% |
| Quantile boost | 200 trees, rate .05, depth 3, leaf 20 | 1,952 | 16.58 / 20.36 | 63.47 | 126.95 | 88.88% | 543.55 | 738.77 | 6.76% / 4.35% |

The booster improves interval score by 349.94 and reduces mean width by 230.36 on the common development observations, while its coverage is about 1.12 percentage points below 90%. The linear interval is also below nominal by about 1.94 points. Coverage alone does not rank interval quality; the jointly proper interval score accounts for misses and width. The median MAE is not directly comparable to Phase 3 mean-oriented MAE without loading and matching its exact OOF keys and origins.

For the selected linear model, raw quantiles cross on 7.99% of common targets and at least one raw prediction is negative on 10.45%; the selected booster crosses on 2.15%, with no raw negative predictions. The correction keeps all those targets. Full candidate scores, warnings, fold scores and row-level audits are in `results/quantile_regression/`.

## Chronological and subgroup diagnostics

The first fold's interval score is materially worse than the later folds for both families. The selected linear model's fold scores are 1350.09, 949.45, 953.49; the booster scores are 893.07, 641.92, 673.33 (consult the exact generated table for unrounded values). This variation is descriptive; it does not identify a causal shift. For the booster, recorded hour 0 has the lowest hour-group coverage, 78.75% of 80 eligible observations. The linear hour-10 group covers 70.73% of 82 observations. Small groups are flagged below the predeclared `n=30` threshold. Exact within-fold residual lag-one correlation for the booster median is approximately 0.570 across 1,945 matched pairs; the miss indicator correlation is 0.207. These patterns motivate checking calibration methods in Phase 5 but cannot prove an optimal window or a general exchangeability result.

Ten empirical/theory figures are under `figures/quantile_regression/`. The forecast trace uses the first 72 hours of fold 1 chosen by chronology. Temporal windows are fixed nonoverlapping seven-day recorded-date blocks; exact-key lag correlations do not bridge missing labels or fold boundaries.

## Limits and implications

Neither fitted family provides a theoretical finite-sample 90% coverage guarantee. Count ties and model error affect observed coverage. The source's time basis and actual count release delay remain unverified, and the recovered working copy is separate from the original Phase 3 folder. The formal calibration/test labels were excluded before model fitting and outcome analysis, but earlier project exposure to the eventual test period remains uncertain. Only the exact-match raw/cleaned/split/config identities and reconstructed fold/sample contract were verified here; the previous Phase 3 row-level outputs were unavailable. Phase 5 must specify actual score release, exchangeability or dependence-aware assumptions, empty-set/support rules and a locked evaluation protocol before interpreting conformal coverage.

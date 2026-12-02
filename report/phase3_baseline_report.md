# Phase 3 — Recorded-clock baseline forecasting report

## Abstract

We compared two exact recorded-clock seasonal references, OLS, Ridge, and deterministic squared-loss tree boosting on three expanding development folds. On 1,952 shared eligible validation hours, 80-stage boosting obtained MAE 155.65 rentals per recorded hour, versus 198.81 for the weekly reference. These are reused development folds for selection, not independent test results. The source timestamp zone, interval labeling, DST treatment, and operational count release delay remain undocumented; this is a restricted recorded-clock proxy study.

## Research objective and Phase 2 prerequisites

The source contains 17,414 hourly records, 2015-01-04 to 2017-01-03, with no altered or dropped observed labels. The processed SHA-256 is `9fb35a159e72cb10b8add109dee016063c8b222a953842c7572434624bc691a8`; raw SHA-256 is `db881c26314329377f81265480856f2fe4fb049fc1e79bd5f548813c99c4c446`. The split manifest SHA-256 is `365923a6f3efe869d458f85eca2c4fddf301ed00f5689f9e016afbd582d3578d`. The earlier readiness decision was `READY_WITH_LIMITATIONS`: 30 non-unit timestamp transitions and 130 apparent missing clock labels cannot be interpreted as physical missing hours. Source semantics and attribution are recorded in `references/source.md`.

Development: `[2015-01-04, 2016-03-17)`; formal calibration: `[2016-03-17, 2016-08-10)`; final test: `[2016-08-10, 2017-01-04)`, all in naive recorded labels. Earlier exploratory work may have exposed the final period, so this cannot be called a pristine blind holdout.

## Forecasting protocol and leakage prevention

For target label `t`, issue before that recorded hour and provisionally assume the completed count at `t−1` is already available. This is a one-recorded-clock-step proxy; whether source labels mark beginnings or endings and the true release latency are unknown. Sequential validation permits actual earlier validation counts as subsequent historical features, without refitting within each block. A future fixed-origin multi-step claim would require a different protocol.

The primary feature vector has exact-key recorded lags 1, 24, and 168, a complete trailing mean of the prior 24 exact clock labels, cyclic hour, weekday and month encodings, and a weekend indicator derived from the recorded label. A missing lag or window makes that target ineligible. All feature keys are earlier than or equal to the assumed issue origin. Realized target-hour weather, publisher holiday/season flags and source row IDs are excluded. Fold means and scales use training examples only. All models use the same learned feature information except seasonal persistence, which uses its reference lag. Projection `max(0, raw prediction)` was specified before scoring.

## Mathematical models and implementation

The equations and solver assumptions are in [Phase 3 mathematical notes](phase3_math_derivations.md). OLS uses twice-reorthogonalized QR; Ridge uses a regularized Gram system with partial pivoting and an unpenalized intercept. Shallow tree boosting fits squared-loss residuals deterministically. This pure Python reference does not reproduce scikit-learn's implementation, and no equivalence of tuning parameters is asserted. All feature definitions and algorithms reside in `src/` and are invoked by the CLI and notebook.

## Temporal validation and tuning

Three contiguous 28-day validation blocks end at the development boundary, with expanding training prefixes. Training labels must be strictly earlier than each block's first forecast origin, retaining a conservative one-clock-hour purge. The folds include 672, 634, and 646 common targets; of 2,008 observed validation targets, 56 fail the predeclared exact-history rule. No real target was set to zero or dropped from the underlying data. Eligibility and reasons are in `results/baselines/evaluation_eligibility.csv`.

Selection minimizes pooled MAE on this fixed common set, with deterministic simpler-model tie breaks. Ridge alpha grid is 0.1, 10, 1000; boosting has only two candidates: 40 or 80 stages, learning rate 0.1, depth 2, minimum leaf 20. This reduced offline CPU grid was frozen in `configs/phase3_baselines.json` before evaluation, whereas the original handoff proposed 12 scikit-learn candidates. The search is therefore limited and should not be called exhaustive. Per-candidate fold records and training MAE are in `results/baselines/hyperparameter_search.csv`.

## Results

Pooled development out-of-fold metrics on the **identical 1,952 targets**; units are rentals per recorded hour. Positive bias means underprediction.

| Candidate | MAE | RMSE | Bias |
|---|---:|---:|---:|
| Seasonal daily (24) | 267.21 | 530.08 | 7.34 |
| Seasonal weekly (168) | 198.81 | 385.69 | 14.43 |
| OLS | 188.40 | 315.17 | 8.98 |
| Ridge α=0.1 | 188.40 | 315.17 | 8.98 |
| Ridge α=10 | 188.40 | 315.16 | 8.97 |
| Ridge α=1000 | 192.55 | 321.05 | 6.41 |
| Boost 40 stages | 181.54 | 278.16 | −34.91 |
| Boost 80 stages | **155.65** | **250.63** | −13.56 |

Weekly seasonality beats daily seasonality. OLS improves on weekly persistence by 10.41 MAE. Ridge α=10 improves on OLS by only about 0.0003 MAE, which is practically negligible; stronger regularization at α=1000 worsens it. Eighty-stage boosting improves on weekly persistence by 43.16 MAE (21.7% on this development population). Model selection and reporting use the same folds, so these differences are descriptive and optimistic as estimates of future tuned-model performance. Raw negative forecasts were projected for seven OLS and seven Ridge α=10 targets; the selected boost candidate had none.

The aggregate table is `results/baselines/model_comparison.csv`; fold results and selected-model predictions are in the corresponding CSV files. On each model’s own eligible population, the seasonal variants each cover 2,000/2,008 validation targets (99.60%), whereas the learned families cover 1,952/2,008 (97.21%). These individually scoped MAEs use different targets and must not be compared directly; see `individual_availability.csv`. The fixed-scope vector figures are in `figures/baselines/`.

## Error diagnostics

Boosting's fold MAE varies: 186.95, 138.01, and 140.39 (see exact fold table). At recorded hour 17 its MAE is 529.24 over 82 observations; at hour 3 it is 37.39 over 80. This indicates strong demand-regime differences, not a causal time-of-day effect. Exact within-fold residual pairs for the selected boost candidate show lag-one Pearson correlation 0.511 over 1,945 pairs and lag-24 correlation 0.391 over 1,824 pairs. Correlation alone does not establish exchangeability failure or a conditional shift. Full subgroup sizes are in `subgroup_metrics.csv` and exact-pair counts in `residual_lag_correlations.csv`.

## Limitations and implications for conformal prediction

The unknown timestamp and count release semantics prevent an operational elapsed-hour claim. The common target mask omits 56 validation hours near gaps, so accuracy is conditional on sufficient history; an online interface returns explicit missing-prediction status. The custom offline implementation and two-candidate boosting grid limit comparison with standard library defaults. No contemporaneous weather or archived weather forecast is available. A separate future period may be required for a genuinely unseen evaluation because earlier EDA exposure is unknown. Residual dependence and error heterogeneity make calibration choices worth investigating in Phase 4 but do not establish coverage. Formal calibration/test outcomes were neither loaded nor scored in this phase.

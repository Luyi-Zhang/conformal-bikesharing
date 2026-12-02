# Phase 3 — Baseline Models: Implementation, Evaluation, and Research Handoff

**Project:** London Bike-Sharing Demand Forecasting with Conformal Prediction under Temporal Dependence and Distribution Shift  
**Audience:** ChatGPT Work acting as a research assistant  
**Prerequisite:** Phase 2 — Exploratory Data Analysis & Data Quality Assurance  
**Estimated student learning time:** 5–7 hours (not an execution deadline)  
**Language:** English for all project artifacts, notebooks, code comments, figures, commit messages, and scientific reports; Chinese for the final user-facing progress summary.

---

## 1. Research objective and scope

Implement and compare four reproducible baseline point-forecasting model families for hourly bike-sharing demand:

1. Seasonal Naive Model (daily and weekly seasonal variants).
2. Ordinary Least Squares (OLS).
3. Ridge Regression.
4. Gradient Boosting Regression.

The purpose is to establish credible controls for subsequent conformal prediction experiments and to understand training error, generalization, regularization, nonlinear relationships, overfitting, and temporal validation. This is a research project, not a leaderboard optimization exercise. An improvement over a naive baseline is an empirical question, not a required outcome.

Phase 3 must deliver mathematical derivations, executable model code, out-of-sample development-set comparisons, diagnostics, a frozen modeling specification for Phase 4, and a verified GitHub synchronization. Do not claim that Phase 3 establishes conformal coverage or that a particular calibration window is optimal. Those are subsequent research questions.

### Non-negotiable rules

- Preserve all existing Phase 1 and Phase 2 results, raw files, cleaned data, audit records, and experiment boundaries. Do not recreate the project or overwrite verified outputs.
- No fabrication of data, results, metrics, citations, test outcomes, execution logs, or GitHub status.
- Never use the final test set or formal calibration set to choose models, features, hyperparameters, transformations, outlier policies, metrics, or calibration windows.
- Do not randomly split or shuffle observations across time. Do not fit transformations on the full dataset.
- Do not treat missing demand as zero, impute labels, smooth real extremes, or exclude difficult test cases to improve performance.
- Do not use future demand, realized future weather, centered rolling statistics, or other variables unavailable at the forecast issuance time.
- Report failures, coverage limitations, and negative findings; do not silently change the task to achieve better scores.
- Prefer CPU-compatible, maintainable Python implementations. No GPU, PyTorch, or excessive hyperparameter search is necessary.
- Do not claim completion without running the actual implementation and verification commands. If a required prerequisite fails, finish only the safely separable work and mark the experiment as blocked or limited.

---

## 2. Step 3.0 — Inspect the existing project and Phase 2 outputs

### 2.1 Locate and verify the project

Inspect the actual project root and Git repository before editing. Use existing directory names and conventions. Read the original `Phase2_EDA_Handoff.md`, if available, together with the *actual* Phase 2 outputs, especially:

- `report/phase3_readiness.md`
- `report/phase2_eda_report.md`
- `results/eda/split_manifest.json`
- `results/eda/data_dictionary.csv`
- `results/eda/validation_report.json`
- `results/eda/cleaning_log.csv` and timestamp-gap/duplicate/flagged-record reports
- the cleaned experiment table (expected `data/processed/london_cleaned.csv`)
- existing tests, dependency files, README, `.gitignore`, Git branch and remote configuration.

Names above are expected paths, not assertions that files exist. Adapt to the verified repository without creating duplicates. The original dataset is expected to be `london_merged.csv` with 17,414 rows and 10 columns before cleaning; use actual verified data, not that expected size as an acceptance target.

Record the cleaned table and raw file SHA-256 values, split manifest hash, Phase 2 readiness status, data provenance and actual schema, observed time span, time basis and timezone confidence, unresolved gaps or ambiguous timestamps, and the relevant row/label eligibility rules. Check that the cleaned file matches the documented version and that earlier audit artifacts support the decisions made. Do not rerun or rewrite cleaning as a side effect of modeling.

### 2.2 Readiness gate

- `READY`: proceed, subject to rechecking that the specific forecast horizon and lag semantics are supported.
- `READY_WITH_LIMITATIONS`: proceed only with tasks compatible with documented limitations. Explicitly distinguish elapsed-hour from recorded-clock-hour experiments; do not interpret an unknown timezone as UTC or London local time. If ambiguity affects the validity of exact seasonal lags, block that experiment rather than using row shifts as a substitute.
- `BLOCKED`, missing inputs, contradictory hashes, unresolved target semantics, incompatible splits, or invalid timestamp identities: stop the affected empirical work. Report concrete evidence and remediation requirements. Implement and test independent synthetic fixtures if useful, but do not describe them as real-data results.

If previous EDA examined the final evaluation period, retain that disclosure. Do not claim that it is a previously unseen holdout. Do not silently replace it; identify any need for a separately locked evaluation protocol.

### 2.3 Freeze the experiment configuration

Honor existing chronological development/calibration/test boundaries exactly, even if the Phase 2 suggestion of 60/20/20 was not used. If the manifest is absent, seek the existing documented design; if none exists, define a proposed chronological split using time boundaries only, clearly label it provisional, and record its rationale before any empirical model selection. Never change boundaries in response to scores. If an existing split is invalid, report the conflict rather than quietly repairing it.

Create a machine-readable Phase 3 configuration containing input hashes, split boundaries and time semantics, forecast horizon, information availability, feature sets, validation folds, model grids, selection metric, postprocessing rule, random seeds, and evaluation eligibility rules. Record a hash of the frozen configuration. Any later necessary protocol revision must have a version, reason, and explicit comparison to the original; never conceal a change after observing results.

---

## 3. Step 3.1 — Define the forecasting task and information set

### 3.1 Target, forecast origin and horizon

Let `y_t = cnt_t` be the count of rentals in the target hourly observation labeled `t`. Verify whether timestamps identify the beginning or end of the observation interval and how completed counts become available. Do not assume that a count for an interval beginning at the issuance timestamp is already known.

Preserve an existing Phase 1/2 forecast contract if documented. Otherwise adopt the following **provisional primary experiment**: one-hour-ahead point forecasts, with a prediction issued before the target hour begins, using only information known at issuance. In the simplified end-labeled discrete-time convention, this is:

$$
\widehat{y}_{t\mid t-h} = f(\mathcal I_{t-h}), \qquad h=1,
$$

where the information set contains only information available at the forecast origin. Translate this notation into the actual start/end labeling and release-time convention. If completed previous-hour counts are assumed immediately available, record that operational assumption; otherwise use the verified delay or a conservative additional lag. If exact elapsed hours cannot be established, label a recorded-clock proxy explicitly and do not claim an elapsed-time guarantee.

The default evaluation is sequential one-step-ahead forecasting: after a real outcome becomes available, it may be used as history for subsequent predictions. Models and preprocessing are not refitted within a validation block. This is not a fixed-origin multi-step forecast; never use actual intermediate outcomes for a multi-step task unless that protocol explicitly allows them.

### 3.2 Feature availability contract

Record each feature's source, reference timestamp, earliest availability timestamp, transformation, missingness rule, and eligibility. Use the same primary feature information for OLS, Ridge, and Gradient Boosting. Seasonal Naive uses only its required historical observations.

| Feature | Primary forecasting treatment |
|---|---|
| Hour, weekday, weekend, month, season | Derived from the verified recorded/local time basis; deterministic and known at issuance. Encode cyclical or categorical variables appropriately. |
| Holiday indicator | Include only if the calendar meaning and advance availability are documented; otherwise omit or derive from a verified calendar under an explicit contract. |
| Demand lags (e.g., 1, 24, 168 hours) | Exact timestamp joins, subject to count release timing and gap/ambiguity checks. |
| Trailing demand statistics | Only fully available historical observations; define duration, interval boundaries, minimum valid observations and missingness handling. |
| Historical weather | Optional only if its availability at issuance is supportable; otherwise omit from the primary specification. |
| Target-hour observed weather (`t1`, `t2`, `hum`, `wind_speed`, `weather_code`) | Not known before the target hour unless archived forecasts issued by the origin exist. Exclude realized future weather from the primary forecast. |
| Audit columns, source row IDs, split labels | Exclude from model inputs. Use solely for traceability and evaluation. |

A separate development-only experiment using target-hour realized weather is permitted **only** if useful and labeled `conditional_on_observed_weather` (an oracle-style conditional benchmark, not a deployable advance forecast). Keep separate metrics and do not use this diagnostic to choose the primary forecast protocol or its winning model. If valid archived weather forecasts exist, verify issuance time before use; never substitute observed weather.

### 3.3 Timestamp-aware feature construction

Do not blindly use `shift(24)` or `shift(168)` on a table with missing hours. Use exact joins against the verified time index, e.g., a target at time `t` looks up the timestamp `t - 24 hours`, then verifies that the corresponding count was available at the origin. For local-clock seasonal matching, distinguish same local hour from an elapsed 24/168-hour lag, especially around DST. Reject ambiguous joins instead of arbitrarily selecting a duplicate. Keep one stable prediction key per valid target.

Trailing windows must have a right endpoint at or before the latest available observation. For example, an end-labeled 24-hour historical mean uses the 24 exact hours through the latest observable count, not the current target or subsequent observations. Require all expected hours for a complete window, or predefine a minimum coverage policy and include an explicit missingness indicator; never fill missing demand solely to make a window regular.

Historical observations before a fold or partition boundary may be used as lag inputs if they were available at issuance. This does not authorize using future validation labels to fit the model or preprocessing. No backward fills, centered windows, future-based interpolation or global data-dependent feature construction.

If a predictor is unavailable, use a documented feature missingness policy learned on the corresponding training data (for model features only), or mark the forecast unavailable. Do not impute the seasonal reference count. Provide a row-level eligibility report; retain real target observations in the underlying dataset.

---

## 4. Step 3.2 — Chronological development validation

### 4.1 Partition roles

| Partition | Allowed use in Phase 3 |
|---|---|
| Development / training | Feature design, training, temporal cross-validation, model selection, diagnostic plots and final refit. |
| Formal calibration | Reserved for Phase 4 conformal scores and calibration. No Phase 3 model selection, fitting, or outcome analysis. |
| Final test | Reserved for the locked future evaluation. No Phase 3 scores, plots, predictions dependent on its labels, or outcome-based decisions. |

Input-file hashes and pre-existing structural manifests may be verified without exposing held-out outcome distributions. Load/filter development data before fitting, displaying descriptive summaries, constructing outcome-derived features, or exporting predictions. Do not put calibration/test labels in Phase 3 notebooks or GitHub artifacts. Do not claim that historical holdouts have never been seen if Phase 2 says otherwise.

### 4.2 Expanding-window rolling-origin validation

Inside the development partition, use the existing validation scheme if present and valid. Otherwise choose deterministic calendar-time folds before examining any model scores. A recommended default is three contiguous validation blocks of 28 days each at the end of development, with expanding training prefixes and the remaining initial history as the first training segment. If this is infeasible, shorten or reduce folds using time coverage and label availability, document the reason before scoring, and require at least two genuinely usable temporal folds for credible comparison. A single fold may be reported as a limitation, not robust validation.

Example (schematic, not the actual split):

```text
Development only                           Reserved
|-----------train 1-----------|val 1|val 2|val 3|  calibration  |  test  |
|----------------train 2------------|val 2|val 3|
|---------------------train 3-------------|val 3|
```

For each fold:

1. Identify target timestamps and the earliest validation forecast origin.
2. Fit on training examples whose labels have actually become available by that origin (apply any horizon/release-time purge at the boundary).
3. Fit all preprocessing, imputation, scaling and categorical encoders on that training fold only.
4. Freeze parameters for the entire validation block; predict sequentially with available historical information.
5. Score only real, eligible target labels in validation. Save exact target/origin keys and missing-prediction reasons.

Do not use random `KFold`, random `train_test_split`, `shuffle=True` splitting, or default row-based splits that silently ignore gaps. A row-based `TimeSeriesSplit` is not sufficient unless its boundaries and elapsed-time interpretation have been validated. Gradient Boosting internal early stopping based on random holdouts must be disabled or replaced with an explicitly temporal procedure.

### 4.3 Fair comparison and score selection

Define the eligible validation target population independent of model predictions: correct target identity, valid real count, required partition membership and forecast origin. For the primary comparative table use an identical common set of target timestamps across all four model families and both seasonal variants, where their required input history and predefined prediction rules permit evaluation. Freeze this comparison mask using input availability, not errors. Do not silently discard model failures; an unexpected non-finite/missing prediction is a failed candidate, not a reason to shrink the comparison set. Also report each model's individual eligibility, coverage, and metrics on its own eligible population separately, clearly marked non-comparable.

Primary selection metric: pooled out-of-fold MAE on the common evaluation population. Show per-fold results and observation counts, and secondary RMSE and mean signed error. Use a predetermined deterministic tie-break (prefer the simpler candidate within the same model family for exact ties, then stable configuration ID; across families prefer Seasonal Naive, OLS, Ridge, then Gradient Boosting for exact ties). If the common set is too small or excludes substantial periods, report it and downgrade readiness rather than hiding the issue. No selection using calibration or test scores.

These development scores are model-selection estimates, not independent final-test generalization estimates. If reporting an unbiased tuned-model development assessment, use additional nested temporal validation; do not relabel the same tuned-on folds as an independent holdout.

---

## 5. Step 3.3 — Seasonal Naive Model

### 5.1 Mathematical formulation

For a fixed seasonal period `s`:

$$
\widehat y_{t\mid o}^{(s)} = y_{t-s}, \qquad t-s \le o,
$$

where `o` is the issuance time and the referenced count must actually be released by `o`. For verified hourly data, evaluate daily seasonality (`s=24`) and weekly seasonality (`s=168`). If the existing experiment uses same local-clock time instead, state and implement that definition consistently. The default horizon of one hour allows both seasonal references when their counts are available; do not extend the formula to longer horizons that would require future observations.

### 5.2 Implementation and interpretation

- Implement a small deterministic timestamp-lookup predictor in `src/` rather than relying on row shifts.
- Return missing predictions with explicit reasons when the exact lag is unavailable or ambiguous. Do not substitute nearest observations, fill missing targets, or silently fall back to another seasonal period.
- Evaluate daily and weekly variants separately; designate the better variant using the locked development metric. Keep both results in the comparison table.
- Explain that seasonal persistence assumes stable recurring patterns and may fail around holidays, abnormal weather, events or long-term demand changes.
- Test missing hours, duplicate keys, a known repeated pattern, the first valid lag, and forecast-origin availability. Record zero fitted parameters and its computational cost honestly.

---

## 6. Step 3.4 — Ordinary Least Squares (OLS)

### 6.1 Required mathematical derivation

Let `X` be the training design matrix including an intercept and `y` the vector of true training counts:

$$
y=X\beta+\varepsilon,\qquad
\widehat\beta=\arg\min_\beta\|y-X\beta\|_2^2.
$$

Expand the loss and differentiate:

$$
L(\beta)=y^\top y-2\beta^\top X^\top y+\beta^\top X^\top X\beta,
$$

$$
\nabla L(\beta)=-2X^\top(y-X\beta),\qquad
X^\top X\widehat\beta=X^\top y.
$$

When `X` has full column rank, the unique solution is

$$
\widehat\beta=(X^\top X)^{-1}X^\top y.
$$

For rank-deficient designs, least-squares fitted values remain unique on the training design, while coefficients need not be unique; discuss the pseudoinverse/minimum-norm solution. Numerically use a stable least-squares solver (e.g., scikit-learn `LinearRegression` or `numpy.linalg.lstsq`), not an explicitly formed inverse of `X.T @ X`. Demonstrate the geometric residual orthogonality condition `X.T @ residual ≈ 0` on an appropriate fixture or training design with a numerical tolerance.

### 6.2 Implementation

- Use a fold-fitted preprocessing pipeline. Treat `weather_code` and season/day/hour categories as categorical if used, not arbitrary ordinal magnitudes. For hour/weekday, use a fixed documented encoding (one-hot with reference categories or sine/cosine) shared across learned model families. Avoid duplicate encodings and redundant intercept columns.
- Impute missing continuous predictors only using training-fitted statistics (e.g., training median), if justified; record missingness indicators where appropriate. For categorical values, use a documented missing-category and unknown-category policy. Do not impute `cnt`.
- Standardize continuous features using only fold-training statistics when needed; use the same linear design transformation for OLS and Ridge to make comparison meaningful. Handle constant features deterministically and record feature names and units.
- Record rank, singular values or condition diagnostics where meaningful, and any multicollinearity warnings. Avoid interpreting non-identifiable coefficients as stable effects.
- Explain model predictions as associations, not causal effects. Conventional iid OLS standard errors are not justified automatically for dependent hourly outcomes; coefficient inference is outside this phase unless separately designed.

---

## 7. Step 3.5 — Ridge Regression

### 7.1 Required mathematical derivation

For centered/scaled predictors, with the intercept unpenalized:

$$
L(b_0,\beta)=\sum_{i=1}^n(y_i-b_0-x_i^\top\beta)^2+\lambda\|\beta\|_2^2,\quad\lambda>0.
$$

Using centered response and design, derive

$$
(X_c^\top X_c+\lambda I)\widehat\beta_\lambda=X_c^\top y_c,
$$

$$
\widehat\beta_\lambda=(X_c^\top X_c+\lambda I)^{-1}X_c^\top y_c,\qquad
\widehat b_0=\bar y-\bar x^\top\widehat\beta_\lambda.
$$

Explain eigenvalue stabilization, coefficient shrinkage, the bias–variance trade-off, and why scale matters. Under appropriate rank conditions, the solution tends to OLS as `lambda` tends to zero; strong regularization shrinks slopes toward zero. Distinguish the sum-of-squared-errors objective from mean-squared-error formulations whose penalty parameter differs by a factor of `n`. Use the library's actual parameter convention, not an assumed equivalence.

### 7.2 Implementation and tuning

- Use `Ridge(fit_intercept=True)` with the same fold-fitted linear feature pipeline as OLS; do not penalize an explicit intercept column.
- Prespecify a modest logarithmic grid (default `alpha`: 0.01, 0.1, 1, 10, 100, 1000; use the existing grid if defined). Log the actual solver and scaling convention.
- Evaluate every candidate on identical chronological folds and comparison targets. Select with the prespecified pooled validation MAE. Keep candidate-level metrics and runtime, including failed candidates and failure reasons.
- Plot validation and training error versus alpha (training errors are diagnostic only, and must be computed on documented comparable training populations). Optionally show coefficient norm versus alpha and selected standardized coefficients; do not claim regularization improved forecasting unless results support it.
- Verify on synthetic fixtures that a larger alpha shrinks the fitted slope norm, that the intercept is not penalized, and that the result agrees with a stable closed-form reference for a well-conditioned problem.

---

## 8. Step 3.6 — Gradient Boosting Regression

### 8.1 Required mathematical explanation

For squared-error loss, start with a constant minimizing empirical loss:

$$
F_0(x)=\arg\min_c\sum_{i=1}^n\tfrac12(y_i-c)^2=\bar y.
$$

At iteration `m`, compute negative gradients (residuals under this loss):

$$
r_{im}=-\left.\frac{\partial L(y_i,F(x_i))}{\partial F(x_i)}\right|_{F=F_{m-1}}=y_i-F_{m-1}(x_i).
$$

Fit a regression tree to these pseudo-residuals; let `h_m(x)` denote the tree with fitted leaf updates. Then

$$
F_m(x)=F_{m-1}(x)+\eta h_m(x),\qquad
F_M(x)=F_0(x)+\eta\sum_{m=1}^M h_m(x).
$$

Explain the sequential correction mechanism, nonlinear interactions, learning rate, tree depth, leaf size and number of boosting stages. If discussing general losses, explain that negative gradients are not necessarily ordinary residuals. Distinguish boosting from random forests and from quantile boosting (reserved for later phases unless already specified).

### 8.2 Implementation and tuning

Use CPU-friendly scikit-learn `GradientBoostingRegressor(loss="squared_error")`, unless the existing project specifies another well-justified implementation. Use the same primary raw information/feature definitions as the linear models. Tree scaling is optional; categorical handling and feature missingness must be fold-fitted and consistent in information content. Make dense/sparse compatibility explicit. Do not add external data or richer future information only to this model.

Default modest grid (12 candidates):

- `n_estimators`: 100, 200
- `learning_rate`: 0.03, 0.1, 0.2
- `max_depth`: 2, 3
- `min_samples_leaf`: 20 (fixed)
- `subsample`: 1.0 (fixed)
- `random_state`: 42 (fixed)
- `n_iter_no_change`: None (disable internal random validation)

Preserve any existing predeclared grid. Record actual parameters, versions, feature handling and seed. Search budget should remain small enough for a normal CPU. If resources prevent the full grid, retain complete logs and report the planned versus executed candidates; do not silently declare a partial search exhaustive.

For overfitting diagnostics, compare training and chronological validation errors as stages increase using staged predictions or predeclared grid results. Explain that higher complexity need not improve out-of-sample performance. Do not use formal calibration or test labels for early stopping, stage selection, feature importance, or plotting. If reporting feature importance, label impurity-based importance limitations and avoid causal claims. Permutation importance, if used, should respect temporal dependencies or explicitly disclose its descriptive limitations.

---

## 9. Step 3.7 — Evaluate performance and diagnose generalization

### 9.1 Metrics

Use raw rental counts per hour and the same prediction postprocessing policy across models. Define signed residual as `e_i = y_i - yhat_i`; positive residual means underprediction.

$$
\mathrm{MAE}=\frac{1}{n}\sum_i |e_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i e_i^2},\qquad
\mathrm{Bias}=\frac{1}{n}\sum_i e_i.
$$

Report MAE, RMSE, signed mean residual, `n`, forecast coverage (predictions / eligible targets), and optional out-of-fold R-squared using a clearly documented denominator. R-squared is undefined for a constant evaluation target and may be negative out of sample. Avoid MAPE as a primary metric because zero/low demand can make it undefined or unstable. No integer rounding before scoring.

Demand is nonnegative, so by default apply the predeclared deterministic projection `yhat = max(0, raw_prediction)` to all four models for the primary metrics. Retain raw predictions, negative-prediction counts, and unprojected metric sensitivity; never alter true labels. The same rule must be frozen for Phase 4 residual construction. If the project already specifies another postprocessing policy, follow it and record it. Do not choose clipping based on holdout outcomes.

Compute pooled metrics directly from all eligible out-of-fold predictions (not by averaging fold RMSEs). Report fold sizes and fold-level metrics; distinguish pooled weighted metrics from equal-fold summaries. Optionally report relative MAE improvement over the prespecified seasonal reference, using the same timestamps and returning undefined when the reference MAE is zero. Record fit and predict durations separately as descriptive runtime measurements.

### 9.2 Required comparisons and figures (development only)

Generate English-labeled, readable tables/figures with model/configuration IDs, sample counts, date scope and units. Use a consistent model order and axis scale. Suggested files under `figures/baselines/`:

1. `01_temporal_validation_design.png` — actual development folds and reserved partition boundaries; no reserved target values.
2. `02_model_performance.png` — MAE/RMSE comparison on common targets, including both seasonal variants.
3. `03_fold_performance.png` — fold-wise variation and sample counts.
4. `04_actual_vs_predicted.png` — development out-of-fold actual vs predicted with a 45-degree reference.
5. `05_forecast_trace.png` — a fixed, predeclared contiguous development validation interval, plotting actual and all primary forecasts; do not pick a favorable period after scoring.
6. `06_ridge_regularization.png` — training/validation error versus alpha.
7. `07_boosting_complexity.png` — training/validation error versus stages or a predeclared complexity comparison.
8. `08_residual_diagnostics.png` — residual distribution and residual autocorrelation at exact available lags (report pair counts and avoid bridging missing hours or inappropriate fold boundaries).
9. `09_error_by_time_group.png` — MAE and signed residual by hour, weekday/weekend and season where supported; report group sample sizes and sparse groups.
10. `10_error_over_time.png` — development out-of-fold error across fixed calendar windows; use this as descriptive evidence for future calibration research.

A weather-error diagnostic may use verified development weather covariates descriptively without making them model inputs. Do not interpret associations as causal effects. Serially dependent errors invalidate naive iid significance testing; do not use ordinary independent-observation t-tests to establish model superiority. If inferential comparisons are added, prespecify a justified dependence-aware method and disclose its assumptions; otherwise report descriptive differences.

### 9.3 Research interpretation

Answer from actual outputs: Which seasonal reference is stronger? Does linear modeling improve over seasonality? Does Ridge reduce instability or improve validation error? Does boosting capture useful nonlinear structure? Where are the largest errors, and do they vary with time or demand regime? Are residuals serially dependent? Are differences stable across validation folds? Do not infer a conditional distribution shift solely from changing marginal errors; acknowledge model misspecification, changing feature distributions and sampling variability.

Explain why a more accurate point predictor need not yield better conformal coverage. Residual dependence and changing error scales motivate Phase 4+ but do not prove exchangeability violations or invalidate every possible conformal method. Do not choose a conformal window on the formal calibration/test set here.

---

## 10. Step 3.8 — Freeze the baseline specification for Phase 4

After model-family hyperparameters and the comparison protocol are locked using development data only, refit the selected configuration for each learned family on the full eligible development training population. Include only labels released by the first future forecast origin under the documented horizon/release-time contract; record any boundary purge. Do not use formal calibration or test outcomes in fitting. Seasonal models require only their frozen lag specification.

Save the fitted preprocessing and model as a single versioned pipeline or reproducible training recipe. If saving serialized model binaries, store them locally in ignored output paths unless repository policy and size/license allow publication; provide checksums, software versions, and a reproducible command. Never load untrusted pickle/joblib binaries. Freeze feature order, model parameters, target semantics, eligibility rules, seed, postprocessing, input hash, split hash and selection rationale. Preserve all four model families as controls; if nominating a primary model, base the nomination on locked development MAE and disclose that tuning and evaluation share development folds.

Provide a stable interface for Phase 4 to generate sequential point predictions for calibration and future test periods with identical feature availability and no refitting on calibration labels unless a later explicitly defined adaptive protocol requires it. Phase 3 does **not** open, score or export formal calibration/test outcomes. Any future update protocol must distinguish model training, model refitting, conformal score availability, and evaluation order. For an online scheme, a score for time `t` is usable only after its outcome is observed.

Phase 4 may compare residual-based split conformal and later quantile-based methods; these are not equivalent to the four point baselines. Mention that classical split conformal finite-sample marginal coverage relies on assumptions such as exchangeability, which require care with time series. No claim of actual coverage or interval width is permitted in Phase 3.

---

## 11. Required deliverables and suggested repository layout

Use actual existing paths where possible, and add only Phase 3-specific artifacts. All paths are relative to the project root.

```text
conformal-bikesharing/
├── data/
│   ├── raw/                         # unchanged; follow repository data policy
│   └── processed/                   # unchanged Phase 2 experiment table
├── notebooks/
│   ├── 01_EDA.ipynb                 # preserve
│   └── 02_Baseline_Models.ipynb
├── src/
│   ├── data_cleaning.py             # preserve
│   ├── features.py                  # timestamp-aware feature logic
│   ├── temporal_validation.py       # temporal folds and eligibility
│   ├── baseline_models.py           # four model families and pipelines
│   └── run_baselines.py             # reproducible CLI / entry point
├── configs/
│   └── phase3_baselines.json
├── figures/
│   ├── eda/                        # preserve
│   └── baselines/
├── results/
│   ├── eda/                        # preserve
│   └── baselines/
│       ├── input_manifest.json
│       ├── feature_availability.csv
│       ├── fold_manifest.csv
│       ├── evaluation_eligibility.csv
│       ├── hyperparameter_search.csv
│       ├── fold_metrics.csv
│       ├── model_comparison.csv
│       ├── development_oof_predictions.csv
│       ├── subgroup_metrics.csv
│       ├── final_model_manifest.json
│       └── validation_report.json
├── tests/
│   ├── test_data_cleaning.py        # preserve and run
│   ├── test_features.py
│   ├── test_temporal_validation.py
│   └── test_baseline_models.py
├── report/
│   ├── phase3_math_derivations.md
│   ├── phase3_baseline_report.md
│   └── phase4_readiness.md
├── references/
├── requirements.txt                 # compatible additions only
├── README.md                        # extend without removing prior content
└── .gitignore                        # protect secrets, local binaries and restricted data
```

The notebook should use shared functions, not duplicate inconsistent implementations. Organize its English Markdown narrative in execution order: task and inputs; forecast contract; data splits; feature engineering; each model's theory and code; validation; comparison; residual diagnostics; limitations; Phase 4 handoff. Keep mathematical derivations accessible to an undergraduate Financial Mathematics student, including dimensions, assumptions, notation and intermediate algebra. The standalone derivation document should connect equations to concrete code/library behavior.

### Output schemas

- `input_manifest.json`: raw/cleaned/config/split hashes, actual paths, time semantics, readiness status, environment, and prior exposure limitations.
- `feature_availability.csv`: name, source, reference offset/window, earliest availability rule, encoding, missingness treatment, and feature-set membership.
- `fold_manifest.csv`: fold ID, training start/end, latest usable training label release, earliest validation origin, validation start/end, eligible counts, and purge rules.
- `evaluation_eligibility.csv`: development target key, model or common-mask ID, eligibility status, explicit reason, and fold ID. No holdout outcomes.
- `hyperparameter_search.csv`: candidate ID, model, parameters, fold ID, metrics, counts, runtime, status and failure reason. Store all attempted candidates.
- `development_oof_predictions.csv`: model/config ID, fold ID, target timestamp, forecast origin, real `y`, raw prediction, scored prediction, residual, common-mask status; include a missing prediction status where relevant. One row per model/config selected for reporting and target key; do not duplicate overlapping fold predictions in pooled scores.
- `fold_metrics.csv` and `model_comparison.csv`: metrics, observation counts, eligibility/coverage, evaluation scope (`common` or `individual`), model/config ID and fold/pooled scope. Distinguish selected models from search candidates.
- `subgroup_metrics.csv`: group type/value, model, counts, metrics and eligibility scope.
- `final_model_manifest.json`: selected parameters, training boundary and data hashes, features/order, preprocessing, horizon/release assumptions, postprocessing, package versions, seed and reproducible loading or fitting instructions.
- `validation_report.json`: executed commands, environment, pass/fail/skip counts, determinism checks, output verification and unresolved limitations. Do not invent or mark skipped tests as passed.

Do not publish row-level target values or processed extracts unless data licensing and repository policy allow them; if necessary keep full predictions and eligibility files local and publish only safe aggregate metrics plus reproducible generation instructions. The full local research record must still exist.

---

## 12. Step 3.9 — Automated verification and reproducibility

Implement real automated tests using `pytest` or the existing framework. Test synthetic fixtures separately from empirical data. At minimum verify:

| Area | Required test |
|---|---|
| Data integrity | Original and cleaned input hashes unchanged before/after; existing split manifest unchanged; valid target counts retained. |
| Seasonal lag | Known daily/weekly pattern yields expected predictions; exact lag with missing hour is unavailable, not the previous row; ambiguous timestamps rejected. |
| Feature leakage | Future target perturbations cannot change earlier features/predictions; target-hour realized weather excluded from the primary feature set; trailing windows contain only available observations. |
| Release time | Training labels and lag inputs are available at the relevant forecast origin; horizon/release-time purge enforced. |
| Fold isolation | Chronological non-overlap, no reserved targets in development folds, no repeated out-of-fold target keys, exact intended fold boundaries. |
| Preprocessing | Training-only scaler/imputer/encoder fit; extreme validation-only values or unseen categories do not change learned training statistics; unknown categories handled. |
| Reserved outcomes | Changing synthetic calibration/test targets leaves training folds, fitted transformations, selected models and all Phase 3 metrics unchanged. |
| OLS | Recover known linear fit; compare with stable least-squares reference; handle rank deficiency and constant inputs without silent failures. |
| Ridge | Verify shrinkage, unpenalized intercept, objective convention and reference solution. |
| Boosting | Fit a small nonlinear fixture; fixed seed gives reproducible predictions; no internal random validation split. |
| Metric math | Known MAE/RMSE/bias values, zero-demand cases, empty inputs, identical keys, correct pooled RMSE, projection rule and missing-prediction behavior. |
| Common mask | Identical target keys for model comparisons; unexpected prediction failures are surfaced rather than excluded. |
| Final pipeline | Saved/retrained pipeline reproduces predictions within a documented numerical tolerance and is trained on development data only. |

Run the entire existing test suite plus new tests. Do not modify older tests merely to suppress failures. Fix genuine implementation bugs, document changes, and rerun. A failing critical leakage/integrity test blocks readiness.

Provide runnable commands from the repository root, adapting to actual package layout. Example (verify and document the real commands):

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.run_baselines --config configs/phase3_baselines.json
jupyter nbconvert --to notebook --execute notebooks/02_Baseline_Models.ipynb --inplace
```

- Use the existing virtual environment or a project-local one, not a global destructive reinstall. Record actual Python, NumPy, Pandas, scikit-learn, Matplotlib, Jupyter and test framework versions. Add only necessary dependencies with compatible versions; preserve existing Phase 2 functionality.
- Execute the notebook from a fresh kernel with no hidden variables or manual output edits. Ensure notebook and CLI use the same shared implementation/configuration and write consistent artifacts. Prefer loading verified results in notebook where appropriate while still supporting end-to-end regeneration through documented commands.
- Run the core pipeline twice independently with the same inputs/configuration; compare fold/feature keys, candidate selection, predictions, and metrics using exact equality or a documented strict floating-point tolerance. Exclude run timestamps/runtimes from deterministic equality. Record actual differences.
- Inspect the generated figures and report for broken links, cropped axes, wrong units, unsupported results, inconsistent numbers and holdout leakage.
- Recheck Phase 2 data/file integrity, tests and artifacts after Phase 3. Do not claim all tests passed unless actually executed successfully.
- If a resource/environment restriction prevents execution, record the exact command, error, and affected outputs. Never present synthetic or cached results as a newly verified empirical run.

---

## 13. Step 3.10 — Scientific report and readiness handoff

### 13.1 `report/phase3_baseline_report.md`

Use English scientific-report style with these sections: Abstract, Research Objective, Data and Phase 2 Prerequisites, Forecasting Protocol and Leakage Prevention, Mathematical Models, Implementation and Hyperparameter Search, Temporal Validation, Results, Error Diagnostics, Limitations, and Implications for Conformal Prediction. Reference actual generated tables/figures with relative paths and clear sample scopes. Explain findings without overstating them. Include appropriate references for methods if available; verify bibliographic details rather than inventing citations.

### 13.2 `report/phase4_readiness.md`

Record the precise frozen primary forecast contract, dataset and split hashes, development model selection, paths and commands for reproducing each baseline, model/postprocessing/feature rules, test evidence, calibration/test isolation status, known limitations, residual diagnostic observations, and what Phase 4 can safely do next. Explicitly distinguish historical observation availability from parameter fitting. Give the following readiness assessment:

- `READY`: prerequisites and critical tests pass, all four families have reproducible valid comparisons, the calibration/test protocol remains protected, and frozen baselines can generate legitimate sequential forecasts for Phase 4.
- `READY_WITH_LIMITATIONS`: a clearly specified restricted protocol remains credible, with no unresolved critical leakage/integrity failure; list exactly which experiments or interpretations are unavailable. For example, recorded-clock forecasting only, restricted covariate availability, limited fold coverage, or unavailable optional diagnostics. Do not use this status to hide missing mandatory baseline experiments.
- `BLOCKED`: core input validity, time/label availability, fair model comparison, isolation, or reproducibility cannot be established; mandatory model families remain unimplemented/unvalidated; or a critical test fails. List the remediation needed.

Assess research readiness separately from GitHub publication status. A repository push does not validate scientific results, and local research completion does not prove synchronization.

---

## 14. Step 3.11 — Synchronize to the existing GitHub repository

**The user explicitly requests that completed Phase 3 work be synchronized to GitHub.** Perform synchronization only after actual execution and verification, using the existing repository, account and intended project branch. Do not create a duplicate repository or change visibility, permissions, remote settings or license without authorization.

### 14.1 Preflight and publication review

- Inspect `git status --short`, `git branch --show-current`, `git remote -v` and recent history. Verify the repository belongs to this bike-sharing project and the remote is the expected GitHub destination. Do not guess a URL. If no verified remote or valid authentication is available, preserve the local work and report the blocker.
- Preserve pre-existing uncommitted user changes. Do not use `git add .` indiscriminately, `git reset --hard`, destructive clean commands, force pushes, or history rewrites. Do not stash unrelated user changes without permission.
- Check the dataset's actual redistribution terms and existing repository data policy. Do not publish raw/cleaned datasets, row-level derived outputs, or large artifacts merely because they exist locally. If license permission is unclear, exclude newly introduced data-bearing files from publication and include lawful acquisition/reproduction instructions. Do not delete or alter previously tracked raw data or rewrite history automatically; report any concern to the user.
- Review notebook outputs, logs, manifests and staged diffs for credentials, access tokens, private paths, account details, sensitive content, calibration/test labels, and restricted data. Do not print credentials or commit secrets. Remove or sanitize only newly generated publication artifacts as needed, retaining local verified research outputs. Never commit virtual environments, caches or unnecessary binaries.
- Update README with Phase 3 objectives, reproducible commands, baseline comparison results on development only, limitations, and a link to the report. Do not label development metrics as final test results. Preserve Phase 1/2 material.

### 14.2 Commit and push

Review the precise Phase 3 file list and stage only intended project changes. Run `git diff --cached --check`, inspect `git diff --cached --stat` and the staged content. Example workflow (replace placeholders using verified repository details):

```bash
git status --short
git branch --show-current
git remote -v
# Stage an explicit reviewed list of authorized Phase 3 files.
git add -- <reviewed-phase3-paths>
git diff --cached --check
git diff --cached --stat
git commit -m "Complete Phase 3 chronological baseline forecasting experiments"
git push <verified-remote> <verified-branch>
```

Do not execute the placeholder commands literally. Follow existing branch conventions and protected-branch rules. If upstream divergence or a conflict exists, do not force push or blindly pull/merge unrelated changes; stop publication and report the state or follow an existing safe project workflow. If protected branch rules require a PR, report it or use the repository's established authorized workflow; do not claim a PR is merged unless confirmed.

### 14.3 Verify remote synchronization

- Record the local commit SHA, verified remote repository URL (without credentials), branch and actual push result.
- Verify the remote branch contains the intended commit, e.g., by checking `git ls-remote --heads <verified-remote> <verified-branch>` against the local commit or confirming ancestry if the remote advanced. Inspect the corresponding GitHub commit/tree if accessible.
- Record a link to the actual remote commit/repository only when verified. Never invent a link or claim success solely from a local commit.
- If sync fails, report `LOCAL_COMPLETE_REMOTE_PENDING` (if research is complete) and the exact non-sensitive error and needed action. Do not ask the user to paste secrets into chat. If Phase 3 is scientifically blocked, do not publish it as completed; retain the work locally and report the issue.

---

## 15. Definition of Done — Mandatory acceptance checklist

- [ ] Actual Phase 2 readiness, cleaned input, audit constraints and frozen split boundaries verified; source data and prior results unchanged.
- [ ] Forecast origin, target interval, horizon, release-time assumption and feature availability documented before model scoring.
- [ ] Exact timestamp-aware lags and leakage-safe trailing features implemented; no future realized weather in the primary forecast.
- [ ] Chronological development folds frozen and verified; calibration/test protected from fitting, tuning and Phase 3 outcome analysis.
- [ ] Seasonal daily and weekly variants, OLS, Ridge and Gradient Boosting implemented and actually run on real eligible data.
- [ ] English mathematical derivations complete, correct and connected to the actual implementations.
- [ ] Hyperparameter search is reproducible, temporal and training-only with complete candidate/fold records.
- [ ] Fair common-target comparison, model-specific availability/coverage, pooled and fold metrics, and postprocessing audit produced.
- [ ] Required diagnostic plots and actual empirical findings produced (any non-applicable optional items explicitly explained).
- [ ] No imputed targets, arbitrary extreme-value removal, hidden exclusions or fabricated results.
- [ ] Final development-only fitted model specifications and reproducible Phase 4 prediction interface frozen.
- [ ] Existing and new tests actually executed; critical tests pass; fresh-kernel notebook execution and independent repeat-run verification recorded.
- [ ] English Phase 3 scientific report, readiness report, README update and safe publication review complete.
- [ ] Intended changes committed and pushed to the verified existing GitHub repository; remote commit verified, or publication explicitly reported as pending with reason.

---

## 16. Work execution order and final user-facing response

Execute in this order: inspect repository and Phase 2 prerequisites; freeze protocol and split/feature rules; implement timestamp-aware features and chronological folds; implement/derive all models; perform development-only training and tuning; evaluate/diagnose on common targets; freeze final baselines; generate English artifacts; run all verification and repeatability checks; review staged publication content; commit/push and verify remote; report outcomes.

In Chinese, give a concise final user-facing summary of actual results: prerequisite status and any unresolved limits, the actual forecast horizon/time basis and partition dates, the baseline comparison table (clearly development validation), selected configurations and rationale, substantive findings including negative findings, test commands/results and reproducibility, Phase 4 readiness, artifact locations, and GitHub repository/branch/commit verification or the exact publication blocker. Disclose all decisions not explicitly dictated by the user, especially default horizon, feature sets, validation design and hyperparameter grids, and distinguish assumptions from verified facts. Do not say the phase is complete if critical acceptance criteria are unmet.

**Research principle:** The purpose of a baseline is to make subsequent claims more credible, not to manufacture impressive accuracy. Fair information sets, reproducible temporal comparisons, honest limitations, and an untouched evaluation protocol are more important than any particular performance number.

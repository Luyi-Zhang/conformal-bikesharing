# Phases 5–8 — Conformal Prediction, Simulation, Empirical Study and Integrated Research Release

**Project:** London Bike-Sharing Demand Forecasting under Temporal Distribution Shift  
**Audience:** ChatGPT Work / research implementation agent  
**Scope:** Phase 5 (5–7 hours), Phase 6 (5–7 hours), Phase 7 (5–7 hours), Phase 8 (4–7 hours); planning estimates only, not completion promises.  
**Deliverable:** One integrated, reproducible Phase 1–8 research repository, a 5–8 page English research report, and an evidence-based English CV project description.  
**Language:** English for all new project artifacts, documentation, source code/comments, notebooks, mathematical derivations, figures, tests and commit messages. Final user-facing status in Chinese.

## 1. Research objective and scientific boundaries

Investigate how calibration-window length interacts with time dependence and distribution shift in uncertainty quantification for hourly bike-sharing demand. Implement CQR independently, validate its statistical foundations under exchangeability, study controlled violations in simulation, and evaluate fixed versus rolling calibration on the actual London data. The novelty sought is a transparent empirical extension of published methodology, not a new coverage theorem or a claim of first discovery.

Proposed questions (hypotheses, never predetermined findings):

- RQ1: Does independently implemented split CQR attain approximately nominal marginal coverage in repeated exchangeable simulations, and how does its sharpness compare with raw quantile intervals and residual-based split conformal?
- RQ2: How do abrupt, gradual, variance and covariate shifts, as well as temporal dependence, affect coverage, width, interval score and adaptation speed for fixed and rolling CQR?
- RQ3: Does a short window adapt more rapidly while yielding noisier thresholds or wider/less reliable intervals? Does a long window retain stale scores? Are these effects scenario-dependent?
- RQ4: Which simulation patterns, if any, are consistent with chronological London bike-sharing forecasts? What cannot be inferred from one historical dataset?

Do not force these hypotheses to hold. Report null, negative or contradictory results. No fabricated observations, scores, figures, timing, sources, passing tests, completion claims or remote GitHub status. Do not optimize on final test data, erase difficult observations, change temporal boundaries silently, or make causal claims from descriptive patterns. The primary empirical estimand is performance on a prespecified sequential forecast protocol; a nominal coverage level is not a guarantee under arbitrary dependence or shift.

## 2. Step 5.0 — Verify and integrate the existing Phase 1–4 inputs

### 2.1 Locate the existing project

Read the actual previous handoffs (`Phase2_EDA_Handoff.md`, `Phase3_Baseline_Models_Handoff.md`, `Phase4_Quantile_Regression_Handoff.md`, or their actual filenames), Phase 1 setup, notebooks, source, configs, manifests, tests, reports, and Git history. Locate the existing local repository and configured remote. Do not create a duplicate project, invent its path or clone over user work. Inspect `git status --short`, current branch, remote configuration and outstanding changes; never discard uncommitted user work. Use actual paths and record a mapping when conventions differ.

Expected inputs (not assertions of existence or validity):

| Prior phase | Required evidence |
|---|---|
| Phase 1 | Project setup, dataset provenance/license, research question, references and environment |
| Phase 2 | Original `london_merged.csv`; actual cleaned table (e.g., `data/processed/london_cleaned.csv`); cleaning log, data dictionary, timestamp gap/duplicate audit, split manifest and validation/readiness report |
| Phase 3 | Baseline models, forecast contract, feature availability table, chronological development fold manifest, eligibility mask, OOF predictions, selected model manifest, reproducible fitting recipes and tests |
| Phase 4 | Frozen linear and gradient-boosted quantile model specifications; selected primary family; quantile levels, raw/corrected endpoint rules, feature schema, development results, model manifest, Phase 5 readiness and validation report |

Validate raw/cleaned file hashes against recorded SHA-256 values; verify row and key counts, target `cnt`, time semantics, label release, forecast horizon, chronological boundaries, eligible targets, feature order, fitted-model provenance, selection records and package versions. A serialized model is optional: regenerate from the frozen recipe if necessary and compare development predictions within declared tolerance. Do not load untrusted pickle/joblib files. Preserve raw data byte-for-byte; do not replace real data with a downloaded lookalike or synthetic data. Synthetic data is permitted only for explicitly labeled simulation and unit tests.

Check whether calibration/test outcomes were previously viewed, used for EDA, tuning, model selection or other decisions. Record actual exposure in `results/integration/holdout_exposure.json`. Distinguish schema/availability checks from outcome exploration. If exposure has occurred, do not describe the data as untouched or repair the claim by relabeling the same sample. Use a genuinely unused authorized evaluation set if one exists; otherwise label the empirical study retrospective/exploratory and explicitly constrain conclusions. Never invent another dataset or boundary to rescue claims.

### 2.2 Readiness gate and repair policy

- `READY`: verified inputs, valid forecast/feature availability contract, no material unresolved defects, and a documented evaluation protocol.
- `READY_WITH_LIMITATIONS`: experiments may proceed within explicitly stated limitations (e.g., recorded-clock rather than verified elapsed-hour timing, or retrospective test exposure). Identify affected claims and outputs.
- `BLOCKED`: missing/unverifiable dataset or split, unresolved serious leakage, conflicting time keys, irreproducible model selection, inaccessible required artifacts, or insufficient data for the primary protocol.

Do not blindly trust a previous readiness flag; actually check critical artifacts. If a necessary prerequisite fails, isolate the affected work. Repair only with a justified, versioned change that preserves earlier outputs and data; rerun affected upstream stages when feasible before accessing test outcomes. Log the reason, before/after hashes, impact, and updated readiness. Do not silently change the study design. Phase 5 synthetic validation and Phase 6 simulation may proceed independently if the London empirical prerequisites are blocked. Deliver partial verified results and report blockers instead of manufacturing success.

### 2.3 Freeze the protocol before formal outcome access

Create `configs/research_protocol.json` and a human-readable `report/research_protocol.md`. Record actual file/config/split hashes; forecast horizon and target/issue/release semantics; base quantile and point model IDs; feature eligibility; alpha; scores and interval policies; simulation DGPs, seeds and repetition counts; methods, window lengths, selection rule, common population, metrics, diagnostic groups, uncertainty methods, software and planned outputs. Commit/hash the protocol before examining formal empirical results. Separate revisions from originals; label all post-outcome analyses exploratory. This is a project-level prespecification, not an assertion of external registered preregistration.

Preserve existing decisions over the defaults below. If any defaults are incompatible, resolve using documented prior contracts or development-only evidence before holdout evaluation. Default alpha=0.10 (90% nominal); optional alpha=0.20 (80%) only if Phase 4 actually provides the corresponding frozen endpoints. Keep the selected Phase 4 quantile model fixed throughout the primary experiments, and keep the selected Phase 3 point model fixed for residual conformal. Do not select either on formal calibration or test outcomes.

## 3. Phase 5 — Theory and independent CQR implementation

### 3.1 Mathematical derivations

Write `report/phase5_math_derivations.md` and a readable notebook. Derive and explain all steps, linking equations to code and using notation consistent with Phase 4.

**Exchangeability.** For observations `Z_i=(X_i,Y_i)`, the joint distribution is invariant under all permutations of the indices. IID implies exchangeability, not conversely. Explain why independent but non-identically distributed observations are not generally exchangeable, why serial correlation and distribution shift can invalidate score-rank symmetry, and why a stationary time series is not necessarily exchangeable. A chronological split by itself does not restore exchangeability. Specify that the proper-training fitted rule is held fixed and calibration/new observations (or scores, conditional on the proper training information as appropriate) must have the required exchangeability. Explain marginal vs conditional, individual vs long-run and finite-sample vs asymptotic coverage. No distribution-free conditional guarantee is implied.

**Score and rank.** With frozen, ordered base quantiles `l(x)` and `u(x)`, define standard CQR nonconformity:

$$
S_i=\max\{l(X_i)-Y_i,\;Y_i-u(X_i)\}.
$$

It is signed: a strictly interior observation may have negative score. With `n` eligible calibration scores, target miscoverage `0<alpha<1`, let

$$
k=\lceil(n+1)(1-\alpha)\rceil,\qquad
Q=\begin{cases}S_{(k)},&k\le n,\\+\infty,&k>n.\end{cases}
$$

`S_(k)` is the kth smallest score, not a linearly interpolated percentile. Derive the rank argument: for exchangeable calibration and new scores, randomly broken ties give a uniform rank among `n+1` scores. With the nonrandom closed-set rule, ties can only make the lower bound conservative. Hence `P(S_new <= Q) >= k/(n+1) >= 1-alpha` when `k<=n`; with no ties, coverage equals `k/(n+1)` and is less than `1-alpha+1/(n+1)`. For `k>n` the full set has coverage one. Clarify assumptions and distinguish unconditional marginal coverage over calibration/new data from conditioning on a realized calibration set or covariate. Do not report the upper bound without its no-ties condition.

**Inversion.** Show step by step that `max(l-y,y-u)<=Q` iff `l-Q<=y<=u+Q`. Therefore

$$
\widehat C_\alpha(x)=[l(x)-Q,\;u(x)+Q].
$$

For a signed negative `Q`, the interval can shrink or become empty; do not silently swap endpoints. If `Q=+infinity`, return the full real line (or documented known support). Example (illustrative): with `n=9`, `alpha=.10`, `k=9` so the maximum score is used; with `n=8`, `k=9>n`, return full support. Show hand-computed examples with positive/negative scores, tied scores, and empty sets.

**Residual split conformal.** For frozen point model `f`, use `R_i=abs(Y_i-f(X_i))`, the same rank convention, and interval `[f(x)-Q_R,f(x)+Q_R]`. Explain symmetric constant-width residual correction versus base input-dependent CQR width. Do not conflate residual scores, pinball loss, interval score and CQR scores.

**Support and crossing.** Apply Phase 4's frozen monotonic quantile repair before scoring and use exactly the same base endpoint rule for calibration and prediction. For counts, intersect the final set with the known nonnegative support, if prespecified: this preserves membership for nonnegative observations, but can produce an empty set when upper bound is negative. Represent empty sets explicitly (`set_kind=empty`, `covered=false`, width=0), not as a fake ordered pair. Do not round predictions by default; optionally intersect with integer support only under a separately declared rule. Preserve raw endpoints, corrected endpoints, threshold, and final set flags. Do not transform an empty set into a singleton or omit it from coverage.

**Signed versus non-shrinking CQR.** Standard signed CQR is the required reference. A separately named conservative variant `CQR_nonshrinking` uses `max(Q,0)` (equivalently scores floored at zero under the same rank). It contains standard CQR, avoids shrinkage and, for ordered nonnegative base intervals, avoids empty sets. It is not the original signed method. If included, freeze it in the protocol; do not switch after seeing test performance. Include standard CQR in tables even if unfavorable.

**Rolling vs fixed.** Explain why recomputing a finite-sample rank in a recent historical window does not automatically confer the exchangeable split-conformal guarantee for future time-series targets. Rolling-window CQR is an empirical strategy, not the ACI algorithm of Gibbs & Candès (2021). If optionally implementing ACI, treat it separately, derive its update and boundary conventions from the paper, and state its long-run rather than per-time guarantee under the paper's precise conditions. ACI is optional, not required for completion; do not falsely label rolling CQR as ACI.

### 3.2 Independent implementation

Use NumPy/Python for the conformal core; no black-box conformal library for the primary implementation. Existing scikit-learn estimators from Phase 4 are appropriate for base quantile fitting. Reuse common metrics from Phase 4 and write focused, tested extensions. Prefer small pure functions with docstrings, shape validation and deterministic behavior. Suggested `src/conformal.py` interface:

```python
cqr_scores(y, lower, upper) -> ndarray
absolute_residual_scores(y, point) -> ndarray
conformal_order_statistic(scores, alpha) -> (threshold, rank, n)
make_cqr_sets(lower, upper, threshold, support=None) -> PredictionSets
make_residual_sets(point, threshold, support=None) -> PredictionSets
```

Validate finite inputs, nonempty eligible calibration samples, shape agreement, valid alpha, ordered base endpoints and explicit missingness handling. Do not silently filter NaN or infinite scores inside the mathematical core; the upstream eligibility layer handles them with logged reasons. Intentional infinite thresholds are distinct from invalid inputs. For rank, guard floating-point boundary errors (e.g., use exact decimal/rational representation of the configured alpha or a tested equivalent) and use `np.partition(scores,k-1)[k-1]` or sorting. `n=0` is uncalibrated/unavailable by default, not evidence of successful calibration. Store rank and count. If an authorized full-support fallback is adopted, flag it separately.

Implement independent reference checks by direct sorting and score-inversion membership; do not merely compare a library function with itself. Use notebooks as explanation and shared source as the implementation of record. Prefer CPU-only, pinned/reproducible dependencies and deterministic seeds. No GPU/PyTorch required.

### 3.3 Synthetic verification before real evaluation

Use hand-computable arrays and a separate exchangeable synthetic validation experiment. Repeatedly generate independent proper-training, calibration and new test observations, fit the base rule only on training (or use a fixed oracle/misspecified base rule clearly labeled), and evaluate marginal coverage across independent repetitions. To check the exact rank prediction, use one independent new score/target per repetition with continuous scores (or treat replicate-level averages as the independent units). A larger pool of targets per calibration set may be used for precision illustrations, but these coverage indicators share the calibration threshold. Do not claim a failed theorem simply because Monte Carlo variability puts a realized estimate below nominal; report standard errors/confidence intervals and compare to exact rank coverage where applicable. Include a tie/discrete example to demonstrate conservativeness.

Minimum verification: 1,000 independent fast rank experiments; increase to 5,000 if inexpensive; freeze actual count and seeds before running. Include calibration sizes 8, 9, 24, 100 at alpha=.10 or analogous sizes for inherited alpha. Clearly distinguish tiny-sample full-support cases and finite-width cases. Store all replicate-level results. For learned quantile models, a smaller predeclared repeat count is acceptable with uncertainty and runtime reporting.

Do not compute final London test results in Phase 5. The real calibration score file may be generated in Phase 7 after the entire Phase 6/7 design and window-selection policy have been frozen. Until then, use synthetic examples and development-only pseudo-calibration for integration smoke tests; do not use formal calibration labels to choose methods/windows. If a previous authorized protocol has already computed formal scores, preserve the audit trail and do not tune from them.

### 3.4 Phase 5 deliverables and acceptance

- `notebooks/04_Conformal_Prediction.ipynb`, `src/conformal.py`, `src/conformal_metrics.py`, `tests/test_conformal.py`, `tests/test_conformal_metrics.py`.
- `report/phase5_math_derivations.md`, `report/phase5_conformal_report.md`, `results/conformal/synthetic_rank_checks.csv`, `validation_report.json`, a small score/rank illustration and coverage-versus-calibration-size figure generated from actual simulation.
- Required tests: both residual signs; exact order statistic/no interpolation; rank boundary and ties; empty input; invalid alpha; nonfinite values; negative thresholds; equality at closed endpoints; empty/full sets; support intersection; consistency of score inversion and membership; reproducibility. Synthetic theorem checks must actually run. No real holdout outcome inspection for method choice.

## 4. Shared forecast and calibration engine (used identically in Phases 6–7)

### 4.1 Event-time contract

Inherit the actual Phase 3/4 contract, not just suggested defaults. For target key `t`, record `target_timestamp`, `forecast_origin`, `label_release_time`, horizon, and the observation interval start/end semantics. A prediction must depend only on information available at its issuance time. At origin `o_t`, a prior target `j` may enter the score history only if its observed label was released by `o_t` and its base prediction was produced with its own valid historical information set. Define the same-timestamp event ordering explicitly: if release at origin is operationally known before issuance, `release<=origin` is allowed; otherwise use strict `<` or a conservative lag. Never use the current target or future labels. If real release time is unknown, state and apply a conservative assumption inherited from earlier phases.

The core must operate on immutable frozen base models, with rolling calibration updating score history only; it is not model retraining. Lagged targets/features may use past test observations after release, as allowed by the prequential protocol, but never for refitting or selecting a model/window. Do not use target-hour observed weather unless valid archived forecasts issued by the origin were verified in the prior forecasting contract. If a prior model used realized target weather, label it an oracle/conditional benchmark or repair the deployable specification on development only before evaluation.

### 4.2 Methods and window semantics

Prespecify the following methods with common quantile endpoints and alpha wherever applicable:

| Method ID | Score pool | Role |
|---|---|---|
| `raw_qr` | None | Uncalibrated Phase 4 interval |
| `fixed_residual` | Initial formal calibration absolute residuals | Classical point-based comparator |
| `fixed_cqr` | Initial formal calibration signed CQR scores | Classical fixed-threshold reference |
| `expanding_cqr` | Initial released calibration scores plus subsequently released eligible test scores | History-length comparator |
| `rolling_cqr_W` | Last W eligible released scores, ordered by target time | Primary window experiment |
| `rolling_residual_W` | Same rolling policy, absolute residual scores | Optional comparison, predeclare |
| `*_nonshrinking` | Same score window, nonnegative correction | Prespecified sensitivity if used |

A fixed threshold uses all eligible calibration scores available before the first eligible test origin; permanently exclude not-yet-released labels from the fixed pool and report boundary exclusions. Expanding/rolling policies start from the same eligible initial history, may incorporate later-released calibration labels and prior released test labels as allowed by the contract, and never include development in primary initial calibration unless expressly prespecified. Fixed pools must never change after initialization. For rolling use the most recent W **eligible scores**, not W rows blindly, and sort by the verified target order; record actual calendar span of the score pool. If delayed/out-of-order releases occur, define insertion and ordering deterministically. Keep the actual label-release cutoff and most recent target/release in the audit.

Proposed primary W values: `24, 72, 168, 336, 720` eligible scores (roughly 1 day, 3 days, 1 week, 2 weeks, 30 days for uninterrupted hourly data). They are counts, not guaranteed elapsed durations. Honor existing prespecified windows. Optional elapsed-time windows require separately named results and validated timestamp arithmetic; never claim row-count windows equal calendar duration around gaps/DST. For a rolling method require at least W available scores for its full-window estimate; report insufficient-history status otherwise. If allowing partial windows, declare a separate method. The theoretical minimum for a finite rank is `ceil(1/alpha)-1` scores for exact alpha; this does not establish reliability or a suitable W. Do not clamp rank to n to hide full-support cases. If an initial formal calibration pool is too short for a W, report it and use a prespecified common warm-up or flag that candidate unavailable, not shorten the official calibration interval after looking at test outcomes.

### 4.3 Prequential implementation and leakage tests

Implement `src/calibration_windows.py` or equivalent. The same engine is used in simulations and empirical evaluation. For all methods generate predictions first, then allow score updates when the corresponding label becomes released. A vectorized offline implementation is acceptable only with equivalence tests to an explicit event-loop reference.

```text
initialize frozen base prediction recipes and calibration histories
for origin in chronological issuance order:
    ingest previously predicted observations whose labels are now available
    construct features from origin-available inputs only
    obtain frozen base forecasts for current target(s)
    for each method:
        build its eligible score pool; compute rank and threshold
        emit prediction set and window audit BEFORE current label is used
    queue current base forecasts for future release-time scoring
# after issuance, attach truth only for evaluation and authorized future history
```

Prevent leakage at partition boundaries, equal timestamps, missing hours, delayed outcomes, multi-horizon issuance and duplicate keys. If several targets share an origin, do not update within that batch with outcomes not already released. Write adversarial tests: modify the current/future target values and assert earlier predictions/thresholds remain unchanged; modify already released targets and verify only subsequently allowed rolling histories change; fixed thresholds remain identical; shuffle input row order then sort/validate or reject it; verify a missing hour is not filled; verify label delay, exact equality ordering, window count and common mask. Test that future realized weather cannot influence primary predictors. If the contract is multi-step, use its release/horizon rules and do not silently evaluate one-step instead.

### 4.4 Common metrics and exceptional sets

For each method and population, report n eligible, n issued, n scored, n finite nonempty, n empty/full/unavailable, issuance fraction, actual denominator, and reasons. For all valid sets including empty/full, report coverage using membership and closed endpoints. Define signed coverage gap `PICP-(1-alpha)`, absolute gap, below/above misses for ordered nonempty intervals, mean/median width, width quantiles, and mean interval score:

$$
IS_\alpha(l,u;y)=(u-l)+\frac{2}{\alpha}(l-y)_++\frac{2}{\alpha}(y-u)_+.
$$

Use this formula only for ordered nonempty intervals with finite endpoints; report full unbounded intervals as infinite width and infinite score (or an explicit infinity status). Empty sets have width zero, but conventional interval score is undefined; report count and a clearly labeled finite-nonempty conditional interval-score summary with its denominator. Do not rank methods by a score computed on different favorable subsets; provide common finite-nonempty sensitivity plus exceptional-set counts. If any exceptional cases occur, present an all-population coverage/width summary and mark score ranking as limited. Do not drop failures from denominators invisibly or convert infinity to zero. For empty sets, ordinary lower/upper miss direction may be ambiguous; report a separate empty-set miss category. Record numeric precision and infinity encoding in CSV/JSON (JSON strict, use explicit status/null rather than nonstandard Infinity). Reuse Phase 4's metrics where compatible.

For comparisons, define a common pre-outcome eligible target mask across methods and shared warm-up requirements. Report all individual method issuance and coverage as well; never select eligibility using realized target magnitude, error, coverage or threshold except separately labeled mathematical finite-set sensitivity. For real target missingness, exclude from scoring only with audited structural/label reasons. Include subgroup n and avoid interpreting tiny groups (default flag n<30, not a deletion rule).

## 5. Phase 6 — Controlled simulation study

### 5.1 Purpose and design

Run a Monte Carlo study to isolate mechanisms that cannot be separately identified from the London series. Study the trade-off between score recency and threshold estimation noise. Preserve the same signed CQR implementation, metrics and history rules used for the later empirical study. The simulation is deliberately synthetic; do not present generated observations as London data or tune the simulation to reproduce a preferred empirical conclusion.

Use two complementary layers: (A) the Phase 5 exchangeable rank sanity checks, and (B) a sequential synthetic forecasting study under controlled shifts. Layer B is not an exchangeability-theorem verification under non-IID conditions. Hold the base model fixed across compared calibration policies. Fit a lightweight base quantile and point model once per replicate on proper training only, or use a fixed analytic base predictor as the primary mechanism-isolation design below; document the distinction. A learned quantile model sensitivity is desirable, not a replacement for the primary controlled design.

### 5.2 Fully specified proposed DGP

Unless a previous valid simulation protocol exists, use the following CPU-friendly defaults. Use synthetic continuous demand-like values, not necessarily nonnegative integer counts; apply no nonnegative support projection in the continuous primary simulation. If adding a count DGP, define its own support, conditional quantile approximation and sensitivity status.

For discrete time t, let `h=t mod 24`, `d=floor(t/24) mod 7`. Generate independent standard normal innovations `eta_t, e_t`; define a covariate `X_t = eta_t + c_t` observed at forecast issuance. Let `m_t = 100 + 20 sin(2*pi*h/24) + 10 cos(2*pi*h/24) + 8 I(d<5) + 12 X_t`, and `sigma(X)=8+6/(1+exp(-X))`. Define standardized error `Z_t = rho Z_(t-1) + sqrt(1-rho^2) e_t`, with `Z_0 ~ N(0,1)` independent. Generate

$$
Y_t=m_t+\sigma(X_t)(b_t+a_t Z_t),\qquad a_t>0.
$$

Baseline analytic quantile predictor is `q_tau(t)=m_t+sigma(X_t)*Phi^{-1}(tau)`; point predictor is `m_t`. These are baseline conditional quantiles/mean given the contemporaneous covariates in the unshifted independent-error regime. For nonzero rho, they omit past-error information by design; do not call them full-history oracle forecasts. The post-shift quantities `a_t,b_t` are never available to the base model. Calendar and X are known by construction. Phase 5 iid rank validation separately uses truly exchangeable scores; calendar variation and heteroskedasticity in this sequential DGP can themselves change the distribution of signed raw scores, so label the unshifted sequential scenario a baseline, not a guaranteed exchangeable control.

Use a proper-training segment of 1,440 steps (for learned-model sensitivity only), a clean initial calibration segment of 1,440 steps and test stream of 2,880 steps. Define change point at test offset 720 (zero-based), with pre-shift `a=1,b=0,c=0`; all indices, units and boundaries must be recorded. Default `rho=0` except dependence scenarios. Use the same history/forecast-release semantics across all policies (one synthetic target per step, label revealed after its prediction, available for the next step). Window W values are inherited from Section 4. Use the Phase 5 metric conventions; keep all steps in the primary common evaluation if feasible.

| Scenario | Change after offset 720 | Strength grid |
|---|---|---|
| Unshifted | No change; independent innovations | baseline |
| Abrupt location | `b_t=delta` (optionally negative sign as separate scenario) | delta=0.5, 1, 2 |
| Gradual location | `b_t=delta*min(1,(t-720+1)/720)` with t here test offset | delta=0.5, 1, 2 |
| Variance inflation | `a_t=scale`, b=0 | scale=1.25, 1.5, 2 |
| Covariate shift | `c_t=delta`; conditional law given X unchanged | delta=0.5, 1, 2 |
| Serial dependence | stationary standardized AR(1) from training onward, no other shift | rho=0.3, 0.7, 0.9 |
| Combined (secondary) | abrupt b=1 and a=1.5 with rho=0.7 | one fixed combination |

Consider negative location shift as a prespecified secondary diagnostic of lower-tail failures. Distinguish covariate shift from conditional/concept shift; a correctly specified conditional quantile model need not lose conditional coverage merely because X changes, though the score distribution and marginal performance can still change. Separate gradual transition from final plateau. If using a learned-model extension, train only on the synthetic proper-training segment, with fixed model parameters chosen from Phase 4 or a synthetic-only design before outcomes; no per-method model changes.

### 5.3 Repetitions, controls and statistical uncertainty

Use a default 200 independent repetitions per scenario/strength (at least 100 for the primary design if documented CPU constraints; never silently truncate). Run a smoke configuration with separate seeds first; freeze production repetition count and seed map before collecting production outputs. Use `numpy.random.SeedSequence` with a deterministic mapping of scenario/strength/replicate to seed, independent streams for innovations/model fitting, and common random numbers across policies on exactly the same replicate. Where comparing strengths using shared innovations, record pairing and do not treat correlated runs as independent. No tuning by production outcomes. If a job fails, record seed, reason, retries, completed n and actual coverage; preserve reproducible checkpointing without duplicate rows. No fake completion counts.

Each replicate yields per-method metrics overall, pre-change, transition and post-change (predeclare precise half-open offsets), coverage trajectories (trailing 168 scored steps, with a specified minimum count), interval width, interval score, and threshold variability. In abrupt scenarios, report adaptation lag using a predeclared descriptive definition: first post-change trailing 168-step coverage at least `1-alpha-0.03` for 24 consecutive evaluated endpoints, restricted to windows entirely after change; record censored/not reached and measurement delay. This is not a theoretical recovery time, and may miss oscillations. For gradual/variance scenarios label its interpretation carefully or omit by prespecification. Report fraction never recovered and avoid treating censored values as zero.

Aggregate by independent replicate, not by pretending all time steps are IID: mean replicate metric, SD, Monte Carlo SE `sd/sqrt(R)`, 95% t interval or replicate-level bootstrap with fixed seed; for comparison use paired differences within replicate, with corresponding uncertainty. For nonlinear summaries report clearly chosen quantiles. Do not equate a Monte Carlo interval with a prediction interval. For coverage curves, show pointwise replicate uncertainty (not simultaneous unless actually constructed). For optional multiplicity-sensitive inference declare adjustment; primary conclusions are descriptive effect sizes, not mass hypothesis tests. Record seed-level and aggregate tables, counts, failures, and exact runtime. Include per-replicate summary and selected prespecified trajectories; avoid huge raw output if deterministic regeneration is possible. Do not select illustrative trajectories based on favorable results.

### 5.4 Required figures and sensitivity

Generate from actual outputs: (1) example DGP trajectory and change marker; (2) coverage vs window by scenario and strength with replicate uncertainty; (3) width/interval score vs window; (4) coverage-width trade-off; (5) rolling coverage trajectory with nominal line and uncertainty; (6) threshold response around shift; (7) heatmap of signed coverage gap vs W and strength, with labeled scales; (8) paired differences relative to fixed CQR; (9) adaptation/censoring summary where defined. Use readable English labels, units, sample/repetition counts and nominal reference. Distinguish method IDs, scenario names and seed settings. Save SVG or PDF vector and PNG where practical. Do not smooth away failures. Show all prespecified scenario-strength combinations or clearly mark unavailable ones.

Required sensitivity: compare at least one alternate alpha if feasible with correctly specified synthetic base quantiles; compare signed and non-shrinking CQR on predeclared subset; evaluate window-size and dependence effects; optionally repeat selected scenarios using learned quantile models. Keep primary and secondary outputs separate; if optional studies are omitted, report why. Do not claim a universally optimal W. Use simulation findings to formulate empirical hypotheses without viewing London test outcomes. Empirical selection is governed by Section 6.1, not chosen after the London test.

### 5.5 Phase 6 deliverables

`notebooks/05_Simulation_Study.ipynb`, `src/simulation.py`, `src/run_simulations.py`, `configs/phase6_simulation.json`, `tests/test_simulation.py`, and `results/simulation/` containing `scenario_manifest.json`, `replicate_metrics.csv`, `aggregate_metrics.csv`, `paired_differences.csv`, `coverage_trajectories.csv`, `adaptation_summary.csv`, `run_manifest.json`, `validation_report.json`; figures under `figures/simulation/`; `report/phase6_simulation_report.md`. Test zero-shift equality of formulas, deterministic seeds, correct AR(1) recurrence and shift onset, known baseline quantile formulas, no leakage, independent replicate IDs, method pairing, metric aggregation and reproducible smoke run. Verify actual production row counts and aggregate tables against raw replicate metrics. Explain any deviation from the proposed defaults and why it was made before production scoring.

## 6. Phase 7 — London empirical study

### 6.1 Lock the empirical protocol before test scoring

Read the Phase 6 report and Phase 4 frozen model manifests. Freeze the empirical config (method IDs, W grid, primary alpha, primary quantile model, point comparator, release and timestamp conventions, common mask, subgroup rules and diagnostic windows). Use all eligible formal calibration data only for calibration, not hyperparameter/window selection. For a single recommended W, either (a) choose from development-only chronological pseudo-calibration and subsequent validation blocks using the fixed primary interval score plus coverage/exception flags, or (b) declare a fixed W based on operational rationale before accessing formal calibration/test outcomes. Default: prespecify W=168 as a weekly-history operational reference, compare every eligible W, and do not select a test-optimal window. If using option (a), perform inner fit/calibration/evaluation splits within development, no reused future-trained quantile models for those pseudo forecasts, and log full decision history. Report the selected W's final score and all other prespecified candidates as comparative results; do not present the retrospectively best W as validated deployment choice. If Phase 6 findings motivate changes, freeze and record them before real outcomes are accessed.

Keep test labels sealed until the script/protocol is ready. If historical files contain target values, enforce separation in code and record access rules. Do not explore formal calibration distributions to choose methods. Do not re-open the test split to tune thresholds, alpha, feature engineering, model or W. The final test is sequential: past test outcomes may be used only after release, exclusively for prespecified lag features and score updates. This is valid for that operational protocol, not an untouched static split-conformal experiment. Record any previous test exposure under Section 2.

### 6.2 Execute the genuine empirical pipeline

Use the actual Phase 2 cleaned data, original chronology and Phase 3/4 feature contracts. No target imputation or removal of genuine extremes. Verify model/preprocessing artifacts were trained only on eligible development labels. Produce frozen point and raw quantile forecasts for calibration and test with the correct origin-safe features. Preserve the Phase 4 crossing correction and count-support convention. Use the formal calibration set to initialize the methods under Section 4, and compute predictions once under the frozen protocol. Record calibration score histories and threshold updates; avoid any fitting on formal calibration/test labels. If label release is assumed rather than observed, label results as conditional on the assumption. Do not use real target-hour weather to claim advance forecasts.

Compare at minimum `raw_qr`, `fixed_residual`, `fixed_cqr`, `expanding_cqr` and all feasible prespecified `rolling_cqr_W`. Use same alpha, origin contract and evaluation target keys; raw QR and all CQR policies must use identical base quantiles for the same target. If point and quantile availability differ, report common population and individual coverage/issuance. Provide alternative quantile-family or non-shrinking sensitivity only if frozen beforehand. Keep any conditional-on-realized-weather diagnostic clearly separate. Do not re-fit during the primary evaluation; optional rolling retraining would be a different experiment, not a hidden component of rolling calibration.

### 6.3 Evaluation, time variation and uncertainty

Produce overall empirical coverage, signed and absolute gap, width, interval score, issuance, empty/full-set counts and miss direction as in Section 4.4. Show fixed vs expanding vs each rolling W, and paired method differences on common eligible targets. Provide time-resolved trajectories with trailing 168 eligible observations by default, separately label actual elapsed span and minimum count; do not use centered windows. Show monthly/weekly summaries, hours of day, weekday/weekend, season and holiday groups when supported by data. Grouped observed demand level and realized weather may be included as explicitly retrospective diagnostics, not deployable predictors; cutpoints for demand/temperature bins must be frozen from development or fixed physical/calendar boundaries. Report counts, denominator, coverage, width and score for every group. Avoid causal interpretations. Small n groups remain visible with warning, not suppressed to improve performance.

Identify coverage deterioration descriptively using a frozen rule, e.g., trailing coverage below nominal minus 0.05 for at least 24 consecutive eligible endpoints once the 168-observation window is full. Report all qualifying episodes with start/end, actual calendar span, subgroup context, counts, fixed and rolling outcomes, and relevant score/threshold behavior. Do not label an episode a confirmed distribution shift merely because coverage fell; possible causes include finite-sample variation, model misspecification, weather, season, covariate shift or dependence. Any newly invented post-hoc diagnostic is exploratory and not used to select the method. Use Phase 2 development evidence as context and compare actual findings to the synthetic scenarios without claiming the real data identify a unique DGP.

Because hourly observations are dependent, do not use IID binomial intervals or ordinary row bootstrap to present precise empirical confidence claims. Primary empirical summaries describe the realized historical stream. If uncertainty estimates are useful, use a paired moving-block bootstrap on the precomputed common-eligible metric contributions with prespecified lengths 24, 168 (and 336 if enough blocks), 1,000 replicates, fixed seed, contiguous time blocks within valid segments; report limitations, effective block count and sensitivity. This is approximate and conditional on the realized forecast stream; it does not rerun the entire online procedure, does not automatically handle nonstationarity, and is not a distribution-free confidence interval. If stationarity/block assumptions are implausible or effective blocks too few, report descriptive paired differences and block-wise variability without formal intervals. Do not cherry-pick block length for significance. No independent replications of the London dataset are implied.

### 6.4 Required empirical figures and outputs

Generate from real predictions: overall coverage/width/interval-score comparisons; coverage vs W; rolling coverage over time with nominal target; representative forecast bands with actual demand for a prespecified early test week and the first qualifying deterioration episode (if any; label selection rule); threshold and score trajectories; hour/weekday and monthly/season subgroup results; coverage-width trade-off; sensitivity and paired differences if applicable. For empty or unbounded sets, show explicit markers/status rather than invented finite bounds. Show gaps where timestamps are missing. Plot data only if redistribution is permitted; otherwise retain local row-level plots and publish aggregate versions. Each figure has a documented source table, unit, legend, n, method ID and nominal coverage; avoid duplicating chart code.

`notebooks/06_Empirical_Study.ipynb`, `src/run_empirical.py`, `configs/phase7_empirical.json`, `results/empirical/input_manifest.json`, `calibration_scores.csv`, `predictions.csv`, `window_audit.csv`, `evaluation_eligibility.csv`, `method_comparison.csv`, `subgroup_metrics.csv`, `rolling_metrics.csv`, `coverage_episodes.csv`, `paired_differences.csv`, `validation_report.json`; `figures/empirical/`; `report/phase7_empirical_report.md`; `tests/test_empirical_protocol.py`. Row-level data stay local unless actual redistribution rights permit. The aggregate artifacts must be reproducibly traceable to local predictions. Tests must check time causality, calibration rank, shared endpoints, fixed-pool immutability, correct score-window membership, common masks, coverage/width recomputation, actual data fingerprints and absence of unauthorized test refitting. Record actual counts and missing/failed results.

## 7. Output schemas and provenance across Phases 5–7

Use actual repository conventions; ensure the following fields or documented equivalents exist. Store stable IDs, units, timezone/time-basis, software and config hashes; write explicit CSV headers for empty tables. Do not write dummy metrics. Use strict JSON, an explicit null/status for non-finite numbers and documented CSV encoding.

| Artifact | Required fields / relationships |
|---|---|
| Protocol / input manifest | dataset and split hashes, phase/model/config versions, source paths, time/release contract, seed map, planned methods and metrics, holdout exposure, readiness, commit/hash |
| Simulation replicate | scenario, strength, replicate ID/seed, method, W, alpha, evaluation segment, n eligible/issued/scored, empty/full counts, coverage, width, interval score, miss rates, threshold variability, runtime, status |
| Simulation aggregate | scenario/strength/method/W/alpha/segment, n successful/failed repeats, metric, mean/SD/MCSE, interval limits, paired comparison basis |
| Prediction | target key, timestamp, origin, label release, split, method/model IDs, config hash, raw/corrected base quantiles, point prediction when applicable, W, n, rank, threshold, final endpoints, set kind, support/postprocess flags, issuance status/reason, common mask; attach actual label and evaluation metrics only at authorized scoring stage |
| Window audit | method, target key, origin, pool count, requested W, score pool oldest/latest target and release, actual time span, membership checksum or reconstructible event IDs, threshold, availability/exception status; fixed-pool identifier |
| Metrics | method/model/alpha/W, population/subgroup, period boundaries, eligible/issued/scored counts, coverage numerator/denominator, width/score denominators, lower/upper misses, empty/full/unavailable counts, metric values and uncertainty method/status |
| Validation | commands, exit codes, test counts, warnings, hashes, runtime/environment, failed/skipped checks, deviations, limitations, publication exclusions |

Where raw trajectories are large, retain deterministic regeneration recipe, compact audits and aggregate evidence; do not imply that omitted raw data are published. Link every report claim to a table/figure and config. Never mix simulation values into empirical tables without an explicit dataset-type field.

## 8. Phase 8 — Integrated research repository, report and release

### 8.1 Merge all eight phases into one coherent project

Use the existing project root and remote. The goal is one research pipeline, not four disconnected notebooks, separate repositories or copied implementations. Reuse Phase 2 cleaning, Phase 3 features and temporal validation, Phase 4 quantile models and metrics, Phase 5 conformal core, Phase 6 DGP/runner and Phase 7 prequential engine. Refactor duplicated functions only when equivalence is tested; preserve previous valid outputs, handoffs and Git history. Do not move or delete unrelated files. If necessary, archive legacy paths with a documented migration map rather than silently replacing them. Keep the actual prior phase numbering if different from the suggested layout. Include previous handoffs under `docs/handoffs/` or link to their existing location, respecting user permissions.

Suggested final structure (adapt rather than duplicate):

```text
conformal-bikesharing/
  README.md
  LICENSE                     # only if user authorized and applicable to own code
  CITATION.cff                # optional; factual authorship only
  requirements.txt / environment lock
  .gitignore
  configs/
    research_protocol.json
    phase3_baselines.json
    phase4_quantiles.json
    phase6_simulation.json
    phase7_empirical.json
  data/
    README.md                 # source, license, acquisition, schema, hashes
    raw/                      # local read-only input; publish only if authorized
    processed/                # local derived dataset unless authorized
  docs/handoffs/              # existing Phase 2–4 + this combined handoff
  notebooks/
    01_EDA.ipynb
    02_Baseline_Models.ipynb
    03_Quantile_Regression.ipynb
    04_Conformal_Prediction.ipynb
    05_Simulation_Study.ipynb
    06_Empirical_Study.ipynb
  src/
    data_cleaning.py
    features.py
    temporal_validation.py
    baseline_models.py
    quantile_models.py
    quantile_metrics.py
    conformal.py
    conformal_metrics.py
    calibration_windows.py
    simulation.py
    run_baselines.py
    run_quantile_regression.py
    run_simulations.py
    run_empirical.py
    run_pipeline.py
  tests/                      # all inherited and new tests
  figures/{eda,baselines,quantile_regression,conformal,simulation,empirical}/
  results/{eda,baselines,quantile_regression,conformal,simulation,empirical,integration}/
  references/                 # verified bibliography and source links, no unauthorized PDFs
  report/
    phase2_eda_report.md
    phase3_math_derivations.md
    phase3_baseline_report.md
    phase4_math_derivations.md
    phase4_quantile_report.md
    phase5_math_derivations.md
    phase5_conformal_report.md
    phase6_simulation_report.md
    phase7_empirical_report.md
    research_protocol.md
    research_report.pdf
    research_report.md or .tex # editable report source
    cv_project_description.md
    limitations.md
    final_readiness.md
```

Include a root-level reproduction entry point, e.g. `python -m src.run_pipeline --config configs/research_protocol.json --stage all`, and documented actual commands for individual stages. The exact CLI must exist and be tested; these examples are proposals, not instructions to claim a nonexistent command. Provide `--smoke` for fast synthetic verification and separate full research mode with explicit data path and authorized held-out execution. Stage dependencies must be checked, with clear fail-fast errors if inputs or hashes differ. Avoid hardcoded personal absolute paths, hidden notebook state, internet-only inputs without documentation or global unseeded RNG. Keep raw immutable and write regenerated outputs to versioned or explicitly designated directories. Avoid accidental test re-scoring during ordinary development; a full reproduction of the already frozen final protocol is allowed with explicit flag and no changes based on outcomes. Provide a lightweight CI/test workflow where appropriate, excluding private data and expensive full simulations; if CI is absent, state that.

### 8.2 English research report (5–8 pages)

Create a polished academic report as PDF plus editable source (Markdown/LaTeX or existing repository convention), default 5–8 pages of main text inclusive of figures/tables and excluding references/optional appendices; record actual page count and the counting convention. Use concise academic English, a clear title, author attribution only when confirmed, abstract (~150–200 words), numbered sections/figures/tables, consistent mathematical notation and references. Suggested title: *Calibration Window Length and Prediction Reliability under Temporal Distribution Shift: A Conformalized Quantile Regression Study of London Bike-Sharing Demand*. Do not claim this is a published/peer-reviewed paper. Avoid invented affiliations, author roles or novel-theorem claims.

Suggested report sequence:

1. Abstract: question, actual method, verified key quantitative findings, caveat about temporal assumptions.
2. Introduction and related work: motivation, research question, distinction between standard CQR reproduction and our window-length extension; concise contribution statement.
3. Data and forecasting design: actual dataset source/period/size, cleaning audit, frozen time partitions, origin/feature availability, selected baseline and quantile models. Include a concise real-data descriptive figure and compact baseline table where useful.
4. Methodology: conditional quantiles/pinball loss summary; CQR score, corrected rank, interval inversion, exchangeability assumptions; fixed, expanding and rolling policies; prespecified evaluation metrics. Detailed derivations stay in phase-specific appendices/docs.
5. Simulation: DGP, scenarios/strengths, windows, repetitions, pairing and uncertainty; one or two informative figures and key numerical results. Explicitly mark all generated data synthetic.
6. Empirical results: common test population, raw/point conformal/fixed/rolling comparison, coverage-width trade-off, time-resolved behavior and actual notable episodes, with table/figure source links.
7. Discussion: interpret simulation/real agreement and disagreement; limitations of exchangeability, dependence, single dataset, forecast-release assumptions, sample size, metric uncertainty and any previous holdout exposure. Distinguish calibration-window updates from adaptive alpha and refitting. Avoid cherry-picking and causal language.
8. Conclusion and future work: calibrated claims supported by results; suggested adaptive methods or wider datasets as future research, not completed experiments.

Use actual numeric values only, generated from verified tables with consistent rounding and denominators; don't hand-type imagined results. Main figures should be readable at page size, captions self-contained, no clipped text or overflowing math. Render the PDF, inspect all pages, compare report values against source tables, check links and bibliography. If PDF generation/rendering is blocked, deliver editable source and clearly mark the PDF requirement unmet. Keep appendices for full grids, tests, and supplementary plots instead of exceeding the main-text scope.

### 8.3 References and attribution

Use original primary sources, verify authors, year, venue, links, and exact theorem/method claims. Core papers:

- Romano, Y., Patterson, E., & Candès, E. J. (2019). *Conformalized Quantile Regression*. Advances in Neural Information Processing Systems, 32. [Official proceedings](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html); [arXiv:1905.03222](https://arxiv.org/abs/1905.03222).
- Gibbs, I., & Candès, E. (2021). *Adaptive Conformal Inference Under Distribution Shift*. Advances in Neural Information Processing Systems, 34. [Official proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html); [arXiv:2106.00170](https://arxiv.org/abs/2106.00170).

Verify the original dataset source/license from Phase 1 and actual source metadata. Cite the source accurately, including access/version where available. Add quantile regression and scoring literature only if verified and actually used. Do not invent DOIs, page numbers, license permissions, or claim exact replication of an original paper's experiments when implementing only the core algorithm on a new dataset. Reference any borrowed code with license compliance; distinguish independent implementation from third-party code. Do not reproduce entire papers or commit restricted PDFs. The 2021 paper motivates distribution-shift research; a fixed-length rolling score window is not its ACI procedure.

### 8.4 README and English CV project description

README: state the research question, independent implementation scope and actual results (with limitations), pipeline diagram, phase navigation, dataset acquisition/license, environment installation, executable reproduction commands, expected outputs, tests, figure/report links, and clear distinction between local/private and public artifacts. Include an honest status table for Phases 1–8 (verified/limited/blocked). Avoid exaggerated benchmark claims and badges claiming tests/CI passed unless verified. Include one overview figure only if generated and permitted. Keep technical depth in reports.

Produce `report/cv_project_description.md` with a concise title, 2–3 English bullets emphasizing mathematical modeling, independent algorithm implementation, temporal validation, Monte Carlo design, and reproducibility; an optional one-sentence portfolio description. Use actual verified metrics only if useful and supported. No fictional publication, supervisor, collaboration or research role. Do not invent numerical improvement. If the user did not personally perform a task, do not falsely describe it as their independent human implementation; describe project contributions accurately and preserve disclosure of AI-assisted workflow where relevant. Example structure, not a completed achievement: “Investigated [verified question] using [actual methods]; compared [actual policies] under [actual scenarios] with [actual validation design].” Replace placeholders only with verified facts.

## 9. Full-project testing and reproducibility gate

Run the inherited and newly added tests, not just inspect code. At minimum:

- Input immutability and data checks: raw/cleaned hashes, schema, chronology, unique keys, gaps, split membership and prior provenance.
- Forecast leakage: training/validation/calibration/test boundaries, origin and release cutoff, future-target mutation, exact lag joins, preprocessing fit population, weather availability, frozen model IDs.
- CQR and metrics: signed score, finite-sample order statistic, no interpolation, ties, alpha/size boundaries, full/empty sets, support intersection, membership inversion, hand-calculated metrics and consistent denominators.
- Simulation: DGP, deterministic seeds, shift onset/strength, AR innovations, common random numbers, paired aggregates, duplicate replicate detection, Monte Carlo uncertainty and reproducible smoke results.
- Empirical: prequential event ordering and delays, fixed pool unchanged, rolling/exact W membership, expanding pool, common base forecasts, future mutation invariance, population/metric cross-check and no test model selection.
- Integration: clean-environment install or documented verified environment, end-to-end smoke run, actual full production stage execution, notebook restart/run-all, report figure links and numeric reconciliation, dependency consistency, relative paths, deterministic repeat of selected outputs.

Use actual test runner (e.g. `python -m pytest -q` if present); capture exact commands, working directory, exit codes, actual pass/fail/skip counts, warnings, runtime, package versions and platform. Execute notebooks in documented dependency order with fresh kernels; ensure outputs are real and not stale. Full simulations must complete at the frozen primary count or be explicitly partial/limited. Repeat a smoke run in a clean output location and compare stable artifacts; for real full outputs compare a justified reproducible subset or full rerun where feasible. Use exact hashes for deterministic tables and declared numeric tolerances for floating-point differences; exclude timestamps/runtime only by documented comparison rule. Do not claim bitwise reproducibility across platforms without evidence. Save `results/integration/validation_report.json`, `artifact_manifest.json` (hashes/provenance), `phase_status.csv`, command log, and `report/final_readiness.md`. If hardware, dependency installation, missing input, or compute budget prevents completion, report actual blocker and affected stage, not a success message. Do not weaken tests solely to pass.

## 10. GitHub synchronization and publication verification

GitHub synchronization is mandatory for the finished integrated project, subject to access and publication rights. Do not create a new repository without user authorization. Use the existing branch/remote and preserve previous history and unrelated work. Before pushing:

1. Verify the intended remote repository identity, current branch, `git status --short`, upstream and recent history. Fetch when access permits. If remote has diverged, reconcile safely without overwriting unrelated changes; stop for unresolved conflict rather than force pushing. Do not change repo visibility, branch protection, access permissions or credentials.
2. Review data/third-party licenses, personal information, local paths, API tokens, `.env`, auth configs, private notebooks, row-level predictions and model binaries. Never publish restricted raw/processed data, row-level derivatives, proprietary PDFs or credentials; use public aggregate artifacts and deterministic local reproduction instructions. If license is unclear, exclude restricted artifacts by default; inspect tracked history for accidental exposure and report it without destructive history rewrite. A code license does not grant data redistribution rights.
3. Inspect `.gitignore`, explicitly stage authorized project files, inspect `git diff --cached --stat` and staged diff, verify report/README links, scan secrets (do not print secrets). Preserve prior valid artifacts and existing user files. Avoid `git add .` without review; do not use reset --hard, force push or mass-delete.
4. Commit verified changes with meaningful English message(s), e.g. `Complete conformal forecasting experiments and integrated research report`. Push to the actual authorized remote branch using the existing authentication. Never fabricate a commit or remote URL; if authentication/permission/network fails, preserve local changes and provide actual error/status.
5. Verify local commit SHA and intended remote branch HEAD (e.g. `git rev-parse HEAD` and `git ls-remote --heads <actual-remote> <actual-branch>` or provider API). Confirm SHA equality or ancestry as appropriate with evidence if concurrent authorized updates occur, and verify actual remote files/README/report are present. A local commit or successful command alone is not proof of remote publication. If remote verification cannot be completed, report `SYNC_UNVERIFIED` rather than success.

Provide the actual repository link, branch, commit SHA, verified remote state and publication exclusions. If prior phase work was already pushed, integrate incrementally rather than rewriting history. All new project content should be English except the Chinese final user summary.

## 11. Definition of done and final response to the user

Mandatory phase gates (evaluate based on real evidence):

| Gate | Required verified evidence |
|---|---|
| Phase 1–4 integration | actual original data/cleaning/model/split artifacts verified, provenance and limitations preserved, no duplicate project |
| Phase 5 | independent signed CQR core, correct theorem/rank/edge cases, actual synthetic verification and tests |
| Phase 6 | frozen DGP and windows, production paired Monte Carlo repetitions, uncertainty, full scenario tables/figures and truthful findings |
| Phase 7 | locked prequential protocol, no unauthorized test tuning, actual fixed/rolling/expanding/raw and residual comparisons, common population, temporal diagnostics and limitations |
| Phase 8 | integrated reproducible pipeline, actual executed tests/notebooks, consistent report source and 5–8 page PDF, CV description, README, verified GitHub synchronization |

For every gate give `READY`, `READY_WITH_LIMITATIONS`, or `BLOCKED` with evidence and outstanding work. Overall project completion requires all mandatory gates satisfied; do not describe partially completed runs or unverified pushes as complete. Separate scientific readiness from publication status. Optional extensions may be omitted if honestly documented. Preserve valid partial work when blocked.

Final response in Chinese, concise but auditable: (1) actual project location and Phase 1–8 status; (2) key real simulation and empirical results with n/repetitions, nominal level, coverage, width and interval score, clear synthetic/empirical labels; (3) comparison and limitations, no universal best-window claim; (4) report and CV paths, reproduction commands and actual test results; (5) GitHub link/branch/SHA and verified status; (6) decisions, deviations, blockers and uncompleted optional/mandatory work. If results are unfavorable, report them faithfully. No promises of future background work.

**Execution order:** verify inputs and freeze design → Phase 5 theory/core/synthetic checks → Phase 6 simulation → freeze Phase 7 protocol before formal outcomes → real calibration and test evaluation → integrate Phases 1–8 → full verification/report/CV → safe GitHub sync and remote verification. Do not skip scientific gates to meet a time estimate.

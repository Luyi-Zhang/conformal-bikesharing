# Phase 5 readiness — BLOCKED for integration with original project

The **standalone recovered-data Phase 4 experiment** fitted both required families and generated development-only intervals, row-level OOF outputs, diagnostic figures, and locally frozen model files. The original Phase 2/3 project repository was not mounted in this execution environment. Its earlier baseline OOF predictions, fitted models and test artifacts could not be inspected or preserved here. Therefore the full prior-output verification and integration required by the handoff remain incomplete; do not describe Phase 5 as ready or the original project as updated. GitHub publication is separately pending because no verified project remote was available.

## Confirmed identities and contract

- Previously uploaded raw data SHA-256: `db881c26314329377f81265480856f2fe4fb049fc1e79bd5f548813c99c4c446`.
- Recovered cleaned bytes SHA-256: `9fb35a159e72cb10b8add109dee016063c8b222a953842c7572434624bc691a8`.
- Reconstructed exact split manifest SHA-256: `365923a6f3efe869d458f85eca2c4fddf301ed00f5689f9e016afbd582d3578d`.
- Reconstructed exact Phase 3 config SHA-256: `e45f2fc7c8c94ab9bc08db5ed5c5cf6d373c045198513f64cd4addd7945eaf1f`.
- Phase 4 frozen config SHA-256: `fa1f848598acace9886173be091f4198b6745fafd2d6a7f7d4021207dd6e801a`.
- Recorded-clock proxy target label `t`, issue origin `t−1`, assumed immediate release of the completed previous label. Physical timezone, DST, interval-label and operational release semantics are unverified. Use exact-key lag 1/24/168 and complete prior 24-key mean; no target-hour observed weather.
- Development ends before 2016-03-17; formal calibration and final test outcomes were not loaded into modeling, analysis or figures. Earlier EDA may have exposed future periods, so pristine holdout status is unknown.

## Locally frozen quantile models

`results/quantile_regression/final_quantile_model_manifest.json` names the selected linear L1 α=0, selected booster (200 stages, .05 rate, depth 3, minimum leaf 20), feature order, software versions, training count, last released training label, config hash and each local joblib checksum. The primary nominated interval base model is booster, selected by pooled development interval score. The quantile levels are .05, .50, .95. `src.predict_quantile_interval.load_frozen_models` checks local checksums and loads only trusted run artifacts; `predict_at` takes a target key and actually released history, returns raw and corrected quantiles, bounds, origin and eligibility reason. Never load downloaded or otherwise untrusted joblib files. The production integration and calibration-time sequential smoke test against the original project remain unverified.

Postprocessing version `sort_then_nonnegative_v1`: sort each row's raw quantile vector, then apply `max(0,q)`; retain raw values. This is an uncalibrated nominal 90% closed interval with no integer rounding. On 1,952 common development OOF records, the selected booster PICP is 88.88%, mean width 543.55 and mean interval score 738.77. These are tuning-fold estimates, not test or conformal results.

## Phase 5 conceptual score contract

Only after the original repository and prior baselines are integrated and the Phase 5 chronological protocol frozen, for a prediction made before outcome `y_i` is released, use the standard CQR score `s_i=max(l_i-y_i, y_i-u_i)` on the formally authorized calibration set. Do not clip negative scores without separately defining a conservative variant. Use `k=ceil((n+1)(1-alpha))`, the kth smallest score when `k<=n`, otherwise an infinite threshold. Set/order/support behavior for negative thresholds and potentially empty sets must be decided before looking at outcomes. Online scores become available only after their real outcomes. Neither thresholds nor calibrated or test coverage were computed in Phase 4.

## What unblocks full readiness

1. Mount or provide the **existing** Phase 2/3 project folder or verified GitHub clone, including `results/baselines/`, tests, reports, and its actual `.git` remote. Merge only the additive Phase 4 files after reviewing pre-existing edits; compare recovered hashes and inherited row-level eligibility/OOF keys with original artifacts.
2. Rerun original Phase 2/3 tests and the Phase 4 test suite in that same project, verify no prior tracked file was altered, execute the notebook with the intended kernel and independently reproduce the stable Phase 4 outputs.
3. Review data licensing and publication-safe files; push only to a verified existing branch and confirm the remote commit. GitHub sync status is **REMOTE_PENDING**, separate from scientific readiness.

# Integrated research release readiness

**Scientific status: READY_WITH_LIMITATIONS. Remote status: see repository commit and Actions.**

The original London raw/cleaned/split/Phase 3 config bytes match recorded SHA-256 fingerprints. The Phase 3 point model is the inherited JSON booster. The original selected Phase 4 booster, its source, configuration, OOF summaries and model manifest were recovered from the user-provided package. Its 1,952 development OOF intervals have width 543.55, interval score 738.77, and coverage 88.88%. The three joblib hashes match the original manifest. Its non-executable tree export agrees with the original sklearn predictions to better than 1e-9 on 201 input rows; that export drives all current London forecasts. A fresh Python 3.13 refit differs slightly in the lower tail from the original Python 3.12 OOF and is kept as an optional diagnostic.

Phase 5 has 70,000 independent synthetic rank repetitions, including the 50,000-repeat n=24 check. Phase 6 has 17 scenario/strength cases × 100 independent streams, 61,200 method-segment replicate rows, zero failures, and 1,026 pointwise trailing-coverage summary rows. Phase 7 has 3,290 eligible calibration forecasts, 3,323 common test forecasts, 29,907 method predictions and no exceptional sets. All fixed/rolling methods use the same original frozen base endpoints and common population. A six-page English PDF plus editable Markdown is present.

The local unit suite, synthetic smoke pipeline and release audit check table-to-report consistency, SHA-256 identities, report links, release exclusions and tracked-file scope. Six Phase 2–7 notebooks were previously executed in fresh processes. Check the remote Actions run for the published commit.

**Interpretive limits:** recorded-clock timezone/DST and interval semantics unknown; actual count-release delay not measured; earlier full-period EDA exposure uncertain; a previous cloud run already evaluated test outcomes. This is a retrospective historical comparison. Exchangeability-based finite-sample coverage is supported by the separate synthetic check and does not carry over automatically to the dependent London stream. Rolling windows are distinct from ACI.

**Publication scope:** preserve the original already tracked raw and cleaned CSV bytes, with TfL/OS/Geomni attribution. New London row-level forecasts, calibration scores, score-window audits, and fitted joblib binaries are local-only; the portable original model, aggregate results, synthetic replicate summaries, source code, notebooks, figures and report are public.

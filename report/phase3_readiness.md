# Phase 3 readiness: READY_WITH_LIMITATIONS

## Validated table and interpretation

- Table: `data/processed/london_cleaned.csv`; SHA-256 `9fb35a159e72cb10b8add109dee016063c8b222a953842c7572434624bc691a8`.
- Raw source: `data/raw/london_merged.csv`; SHA-256 `db881c26314329377f81265480856f2fe4fb049fc1e79bd5f548813c99c4c446`.
- Read with Python `csv.DictReader(..., encoding='utf-8', newline='')`; parse `timestamp` with `%Y-%m-%d %H:%M:%S`, numeric source fields with `float`, and time-derived integer fields as integers. `results/eda/data_dictionary.csv` defines each field. CSV has no inherent dtype or timezone metadata; do not localize or convert the timestamps automatically.
- 17,414 original and output rows, from 2015-01-04 00:00:00 through 2017-01-03 23:00:00 in **unknown-zone naive recorded time**. No excluded rows, corrected values, source timestamp duplicates, missing feature cells, or missing target cells. Thirty non-unit timestamp transitions and 130 apparent missing naive hour labels are unresolved; neither missing hours nor zero labels were manufactured. All valid extremes and the observed zero are retained. The zero at 2015-03-29 01:00 is flagged as potentially DST-adjacent, not changed.
- Audits are in `results/eda/`: `missingness.csv`, `timestamp_gaps.csv`, `duplicate_records.csv`, `flagged_observations.csv`, `cleaning_log.csv`, `isolated_rows.csv`, `source_row_map.csv`, `data_quality_summary.json`, and `validation_report.json`. The 445 flags are development-only diagnostics, excluded from model features. Source row IDs likewise remain outside the processed model table.

## Provisional chronological boundary

| Partition | Recorded-time interval [start, end) | Rows and observed valid labels | Permitted use |
|---|---|---:|---|
| Development | 2015-01-04 00:00 to 2016-03-17 00:00 | 10,459 | EDA, model design, chronological rolling-origin validation |
| Calibration | 2016-03-17 00:00 to 2016-08-10 00:00 | 3,469 | Predefined conformal calibration, not model tuning |
| Test | 2016-08-10 00:00 to 2017-01-04 00:00 | 3,486 | One-time evaluation under a frozen design |

The split is provisional, based only on elapsed source range and complete recorded dates. `results/eda/split_manifest.json` is authoritative. Earlier project work may have exposed later data, so a pristine previously unseen test cannot be promised. If prior decisions relied on those outcomes, arrange an independent future period or an explicitly limited retrospective evaluation.

## Scope that can proceed

A restricted *recorded-time* conditional-demand experiment can use chronological source observations and only predictors genuinely available at prediction issue time. A record-count calibration window can be compared in development rolling validation. Do not infer that a fixed number of records equals a physical number of hours. Do not use source row IDs, target-derived flags, future labels, centered smoothing, or all-sample learned preprocessing as predictors. Keep every observed valid target in evaluation, including zero and extreme values. Missing future data must remain unlabelled; current data have no missing source cells.

Before building a predictive model, pre-register the prediction issue time, target hour, forecast horizon, and whether the task is contemporaneous **conditional prediction with observed target-hour weather** or a true advance forecast using information available then. No historical weather forecast fields were supplied. Any scaling, imputation, target transform, categorical encoding learned from data, or lag/rolling construction must be fitted within the relevant development training window and use only earlier available observations. Ordinary row `shift(k)` is not a k-hour lag across gaps. A simple seasonal/hour baseline and a weather-aware baseline can be compared using chronological validation. Candidate conformal choices include fixed versus recent record-count calibration and stratified diagnostics; empirical coverage, average interval width, and recorded-time subgroup performance should be reported. Serial dependence limits standard exchangeability-based marginal guarantees; no guarantee or coverage estimate is claimed here.

## Blocked experiment classes and unresolved evidence

Physical elapsed-hour lags, exact 24/168-hour lead targets, DST-aware calendar features, and physical-time calibration windows are **blocked** until the publisher's timezone and DST convention are verified or an independently documented time mapping is supplied. The 30 candidate gaps cannot be silently filled or all interpreted as missing physical hours. Advance weather-dependent forecasting is blocked until the issue-time availability of weather inputs is specified or appropriate historical forecasts are obtained. An unqualified blind-test claim is blocked by uncertain previous exposure.

**Decision:** `READY_WITH_LIMITATIONS` for restricted chronological recorded-time experiments and model prototyping; **not ready** for the physical-hour and advance-forecast versions of the intended conformal experiment. These limits must be resolved in the Phase 3 protocol before reporting a full forecasting result.

## Verification record

On 2026-12-01, Python 3.13.12 ran `python3 -m unittest discover -s tests -v`: 5 tests passed, 0 failures. `python3 tools_run_notebook.py notebooks/01_EDA.ipynb` executed all four code cells from a fresh process and created `01_EDA_executed.ipynb`. The processed CSV was round-tripped, source hash checked before and after, deterministic independent reruns compared, and 16 SVG files parsed. Jupyter packages and PNG conversion were unavailable because the package index could not be resolved; native Jupyter execution and visual raster inspection remain unverified. Run the same commands after dependency/network access is restored, and optionally open the notebook in Jupyter to confirm native execution.

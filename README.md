# Conformal Bike-Sharing: London Demand Under Temporal Shift

An ongoing research project on hourly London cycle-hire demand and the reliability of prediction intervals under temporal dependence and changing distributions. The project contains a reproducible source audit and exploratory analysis (Phase 2), plus recorded-clock baseline model experiments (Phase 3). No conformal coverage or final-test performance is claimed yet.

## Research question

How do the choice and recency of calibration data affect the coverage and width of conformal prediction intervals for bike-sharing demand? The eventual forecast issue time, horizon, and available weather inputs must be fixed before the Phase 3 experiment.

## Current evidence

- 17,414 recorded hourly observations spanning 2015-01-04 through 2017-01-03. All source rows and valid observed targets are retained.
- No missing source cells or duplicate recorded timestamps. There are 30 non-unit transitions (130 apparent missing naive hour labels); the source timezone and DST handling are unresolved.
- A provisional chronological development/calibration/test split is frozen before exploratory outcome analysis. Statistics and figures use development data only.
- Zero and high demand observations are kept. Development-only flags identify 445 observations for review and are never model inputs or removal rules.
- Phase 3 status: **READY_WITH_LIMITATIONS** for restricted recorded-time experiments. Physical-hour lags, advance weather-dependent forecasting, and an unqualified blind-test claim need further evidence.

See the [research report](report/phase2_eda_report.md), [Phase 3 readiness memo](report/phase3_readiness.md), and [source notes](references/source.md) for methods, exact counts, and limitations.

## Repository layout

```text
data/raw/                  Supplied source CSV, kept unchanged
data/processed/            Audited experiment table
notebooks/                 EDA notebook and executed copy
src/                       Shared audit and analysis implementation
figures/eda/               Development-only vector charts
results/eda/               Split manifest, tables, audit trail, test logs
tests/                     Synthetic edge cases and source invariants
references/                Publisher metadata and source attribution
report/                    Phase 2 findings and Phase 3 decision
input/                     Original Phase 2 handoff protocol
```

The source SHA-256 is `db881c26314329377f81265480856f2fe4fb049fc1e79bd5f548813c99c4c446`. The processed table SHA-256 is `9fb35a159e72cb10b8add109dee016063c8b222a953842c7572434624bc691a8`.

## Reproduce Phase 2

Python 3.9+ is sufficient; the current pipeline uses only the standard library and does not need a GPU. From the repository root:

```bash
python3 -m unittest discover -s tests -v
python3 tools_run_notebook.py notebooks/01_EDA.ipynb
```

The second command runs every code cell in a fresh process and saves `notebooks/01_EDA_executed.ipynb`. The notebook invokes the same `src/` functions as the tests. It expects the repository root as working directory. Sixteen charts are exported as SVG; native Jupyter execution, PNG export, and raster visual review were not verified in the original environment. See [test logs](results/eda/test_execution.log) and [notebook execution log](results/eda/notebook_execution.log).

## Data provenance and attribution

The dataset was prepared by Hristo Mavrodiev from Transport for London cycle hire starts, Freemeteo weather, and UK holiday data. See the [publisher dataset](https://www.kaggle.com/datasets/hmavrodiev/london-bike-sharing-dataset) and [author metadata](https://github.com/hristo-mavrodiev/London_bicycle_predictions/blob/master/README.md). **Powered by TfL Open Data.** Contains OS data © Crown copyright and database rights 2016 and Geomni UK Map data © and database rights [2019]. This is an independent student analysis and is not endorsed by TfL.

## Phase 3: recorded-clock baseline prototype

Phase 3 implements exact-key daily and weekly seasonal persistence, OLS, Ridge, and deterministic shallow-tree squared-loss boosting. All current model scores use **development-only** expanding-window folds; calibration and test outcomes are reserved. The provisional operational contract assumes a completed previous recorded-hour count is released immediately. Unknown timezone, DST handling, timestamp interval labeling and release latency prevent an elapsed-hour or fully deployed advance-forecast claim.

Run `python3 -m unittest discover -s tests -v` and `python3 -m src.run_baselines` from the project root. The implementation requires only Python's standard library because this local environment could not resolve the package index for scikit-learn. Its locked, reduced CPU grid is documented in [the Phase 3 configuration](configs/phase3_baselines.json). See [model report](report/phase3_baseline_report.md), [mathematics](report/phase3_math_derivations.md), and [Phase 4 handoff](report/phase4_readiness.md) for results and limits. Re-run and verify independently before citing the estimates. This directory currently has no `.git` metadata or verified GitHub remote; remote publication is pending.

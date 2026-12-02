# Conformal Bike-Sharing: London demand under temporal shift

This AI-assisted research portfolio integrates the London source audit, temporal baselines, quantile regression, independent signed conformalized quantile regression (CQR), controlled simulation, and retrospective recorded-clock evaluation. It is not a peer-reviewed paper or a new coverage theorem.

## Key results

| Setting | Fixed signed CQR | Rolling CQR W=168 |
|---|---:|---:|
| Synthetic abrupt location shift strength 1, post plateau, 100 independent replicates | 73.54% coverage; width 36.20; interval score 71.00 | 90.57%; width 51.17; score 61.06 |
| London retrospective, 3,323 common test targets | 91.78% coverage; width 705.26 rentals; score 967.25 | 91.00%; width 714.76; score 971.37 |

The London rates use the **original selected Phase 4 model**, recovered from the user-provided research package and exported to a safe numeric [JSON artifact](results/quantile_regression/boost_03_portable.json). The exported predictor agrees with all three checksum-verified sklearn models within 1e-9 on a 201-row comparison. The original development OOF report records 88.88% coverage, width 543.55 and interval score 738.77. W=168 was a recorded operational reference, not picked from the test. See the [six-page report](report/research_report.pdf), [editable source](report/research_report.md), [method comparison](results/empirical/method_comparison.csv), and [limitations](report/limitations.md).

## Pipeline and phase status

Original London CSV → audited chronological split → development-only point and quantile models → signed CQR and synthetic rank checks → controlled synthetic shifts and released-score London evaluation → report.

| Phase | Verified scope and limits | Evidence |
|---|---|---|
| 1 | Publisher metadata and attribution | [Source notes](references/source.md) |
| 2 | Cleaning, EDA, split and fingerprints | [EDA report](report/phase2_eda_report.md), [split](results/eda/split_manifest.json) |
| 3 | Four baseline families, selected point booster | [Baseline report](report/phase3_baseline_report.md), [manifest](results/baselines/final_model_manifest.json) |
| 4 | Original selected quantile booster and complete research package recovered; safe portable inference | [Original report](report/phase4_quantile_report.md), [source manifest](results/quantile_regression/final_quantile_model_manifest.json) |
| 5 | Signed CQR, tests and 70,000 independent rank repetitions | [Derivation](report/phase5_math_derivations.md), [rank validation](results/conformal/validation_report.json) |
| 6 | 17 scenario/strength combinations × 100 independent streams | [Simulation report](report/phase6_simulation_report.md), [manifest](results/simulation/run_manifest.json) |
| 7 | 3,290 calibration and 3,323 common test forecasts, retrospective | [Empirical report](report/phase7_empirical_report.md), [manifest](results/empirical/input_manifest.json) |
| 8 | Integrated code, figures, six-page PDF, tests and CV text | [Final readiness](report/final_readiness.md) |

The [protocol](configs/research_protocol.json) records alpha=.10, methods, windows, hashes and seed. [Holdout exposure](results/integration/holdout_exposure.json) states that a previous cloud evaluation already viewed London test labels.

## Reproduce

CPU-only Python 3.13 with [requirements.txt](requirements.txt) was used for Phases 5–8. The original Phase 4 run used Python 3.12 and scikit-learn 1.8.0. From the repository root:

~~~bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.run_pipeline --stage all --smoke
~~~

Smoke runs the unit tests and one synthetic stream in `results/simulation_smoke/`; it does not evaluate London test outcomes. Full explicit reproduction of the **already viewed** retrospective stream:

~~~bash
.venv/bin/python -m src.run_pipeline --stage all --allow-retrospective-test
~~~

This loads the committed, original-model numeric tree artifact, runs rank checks and 1,700 synthetic streams, then evaluates London and regenerates figures and report. It takes several minutes on CPU. Individual stages: `--stage tests|quantiles|rank|simulation|empirical|figures|report`; `empirical` requires `--allow-retrospective-test`. The optional `quantiles` stage refits the original recipe as a diagnostic; Python 3.13 produces small lower-tail differences from the original Python 3.12 OOF, so its outputs are kept separate from the frozen model. To re-export the JSON, obtain the trusted Phase 4 ZIP and verify each joblib SHA against the committed manifest before running `python -m src.export_quantile_models`. The notebooks explain the shared source implementation and run via `python tools_run_notebook.py notebooks/04_Conformal_Prediction.ipynb`. Run `python -m unittest discover -s tests -v` for tests. [Research smoke CI](.github/workflows/research-smoke.yml) checks source and synthetic behavior.

## Files and publication boundary

The raw and cleaned CSVs were already tracked in the original repository; this revision preserves their bytes. Source SHA-256 `db881c26314329377f81265480856f2fe4fb049fc1e79bd5f548813c99c4c446`; cleaned SHA-256 `9fb35a159e72cb10b8add109dee016063c8b222a953842c7572434624bc691a8`. `src/` is the implementation of record, `notebooks/` narrates it, `figures/` holds vector charts, `results/` publishes aggregate tables and manifests, and `report/` holds analyses, the [PDF](report/research_report.pdf), and the [CV description](report/cv_project_description.md). Row-level London predictions, calibration scores, audits and pickle model binaries are ignored; the original selected model is published as non-executable numeric JSON. The [Phase 5–8 handoff](input/Phase5_to_8_Integrated_Research_Handoff.md) is retained.

## Source and limits

The [publisher dataset](https://www.kaggle.com/datasets/hmavrodiev/london-bike-sharing-dataset) combines TfL rentals with weather and holidays. **Powered by TfL Open Data.** Contains OS data © Crown copyright and database rights 2016 and Geomni UK Map data © and database rights [2019]. No endorsement by TfL is implied. [Romano, Patterson and Candès (2019)](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html) introduced CQR; [Gibbs and Candès (2021)](https://proceedings.neurips.cc/paper_files/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html) motivate shift research. Rolling score windows here are not ACI.

Timezone, DST handling, observation-interval labeling and actual count-release latency are unverified. The restricted proxy issues at recorded key t−1, uses exact-key history and assumes the previous completed count is released immediately. Previous full-period EDA exposure is uncertain and a cloud run already examined test outcomes. London findings are retrospective and do not inherit an exchangeable finite-sample guarantee under temporal dependence.

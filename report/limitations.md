# Interpretation and publication limits

- The London timestamp is a naive recorded clock; timezone, DST semantics, observed interval start/end and operational label release are unverified. One recorded-hour-ahead results depend on an assumed immediate release of the prior completed count.
- The original Phase 4 package was recovered, and all three selected model hashes match its manifest. Its safe numeric export agrees with the original sklearn models to better than 1e-9 on a 201-row check. Refitting its recipe on Python 3.13 yields small lower-tail differences from the original Python 3.12 development OOF; empirical predictions here use the frozen original models.
- Earlier Phase 2 EDA may have exposed reserved labels; an earlier cloud evaluation already inspected London test labels. All current empirical findings are retrospective and exploratory.
- Serial dependence and temporal shift can invalidate exchangeable score-rank symmetry. Rolling score windows are empirical policies, not the ACI algorithm or a finite-sample per-target coverage guarantee.
- One city and one historical stream do not identify a unique shift mechanism. Monte Carlo t intervals use independent synthetic replicates and do not quantify uncertainty in this single dependent London stream.
- Generated raw/cleaned data were already tracked in the original GitHub repository. This revision does not modify their bytes. The source publisher lists TfL reuse conditions and attribution; public use should preserve those terms. New row-level forecasts and score histories remain local.
- Earlier cloud test figures are not treated as independent holdout evidence. Remote build status must be verified on GitHub.

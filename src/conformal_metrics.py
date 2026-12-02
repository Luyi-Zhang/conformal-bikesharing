"""Coverage and interval score with explicit exceptional-set denominators."""
import numpy as np

def evaluate(y, sets, alpha=.1):
    y = np.asarray(y, dtype=float)
    if not len(y) or y.shape != sets.lower.shape or not np.all(np.isfinite(y)): raise ValueError("target")
    hit = sets.contains(y)
    finite = sets.kind == "finite"
    empty = sets.kind == "empty"
    full = sets.kind == "full"
    lo, hi = sets.lower[finite], sets.upper[finite]
    yf = y[finite]
    width = hi - lo
    score = width + 2 / alpha * np.maximum(lo - yf, 0) + 2 / alpha * np.maximum(yf - hi, 0)
    return dict(n=len(y), n_finite=int(sum(finite)), n_empty=int(sum(empty)), n_full=int(sum(full)),
                coverage=float(hit.mean()), coverage_gap=float(hit.mean() - (1-alpha)),
                mean_width=float(width.mean()) if len(width) else None,
                mean_interval_score=float(score.mean()) if len(score) else None,
                lower_miss=int(sum(yf < lo)), upper_miss=int(sum(yf > hi)))

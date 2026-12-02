"""Independent split conformal prediction for ordered base intervals."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import numpy as np

@dataclass(frozen=True)
class PredictionSets:
    lower: np.ndarray
    upper: np.ndarray
    kind: np.ndarray

    def contains(self, y):
        y = np.asarray(y, dtype=float)
        if y.shape != self.lower.shape or not np.all(np.isfinite(y)):
            raise ValueError("target shape or values")
        return (self.kind == "full") | ((self.kind == "finite") & (self.lower <= y) & (y <= self.upper))

def _finite(*arrays):
    vals = [np.asarray(x, dtype=float) for x in arrays]
    if not vals or not all(x.shape == vals[0].shape for x in vals):
        raise ValueError("shape mismatch")
    if not all(np.all(np.isfinite(x)) for x in vals):
        raise ValueError("nonfinite input")
    return vals

def cqr_scores(y, lower, upper):
    y, lower, upper = _finite(y, lower, upper)
    if np.any(lower > upper): raise ValueError("crossing interval")
    return np.maximum(lower - y, y - upper)

def absolute_residual_scores(y, point):
    y, point = _finite(y, point)
    return np.abs(y - point)

def conformal_order_statistic(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError("scores must be nonempty finite vector")
    a = Decimal(str(alpha))
    if not 0 < a < 1: raise ValueError("alpha")
    n = len(scores)
    k = int((Decimal(n + 1) * (1 - a)).to_integral_value(rounding=ROUND_CEILING))
    return (float(np.partition(scores, k - 1)[k - 1]) if k <= n else float("inf"), k, n)

def make_cqr_sets(lower, upper, threshold, support=None):
    lower, upper = _finite(lower, upper)
    if np.any(lower > upper) or np.isnan(threshold) or threshold == float("-inf"):
        raise ValueError("invalid interval or threshold")
    if np.isposinf(threshold):
        lo = np.full(lower.shape, -np.inf)
        hi = np.full(lower.shape, np.inf)
    else:
        lo, hi = lower - threshold, upper + threshold
    if support is not None:
        if support != "nonnegative": raise ValueError("unknown support")
        lo = np.maximum(lo, 0)
    kind = np.where(lo > hi, "empty", np.where(np.isneginf(lo) | np.isposinf(hi), "full", "finite"))
    return PredictionSets(lo, hi, kind)

def make_residual_sets(point, threshold, support=None):
    point, = _finite(point)
    return make_cqr_sets(point, point, threshold, support)

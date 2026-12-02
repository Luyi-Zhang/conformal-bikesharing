"""Outcome-safe postprocessing and proper scores for a fixed quantile grid."""
from __future__ import annotations
import numpy as np


def validate_levels(levels):
    q = np.asarray(levels, dtype=float)
    if q.ndim != 1 or len(q) < 3 or not np.all(np.isfinite(q)) or not np.all((0 < q) & (q < 1)) or not np.all(np.diff(q) > 0):
        raise ValueError('levels must be finite, distinct, strictly increasing in (0,1)')
    return q


def pinball(y, qhat, tau):
    if not np.isfinite(tau) or not 0 < tau < 1:
        raise ValueError('tau must lie in (0,1)')
    y, qhat = np.broadcast_arrays(np.asarray(y, dtype=float), np.asarray(qhat, dtype=float))
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(qhat))):
        raise ValueError('nonfinite target or prediction')
    u = y - qhat
    return np.maximum(tau*u, (tau-1)*u)


def crossing_audit(raw):
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] < 3 or not np.all(np.isfinite(raw)):
        raise ValueError('raw predictions must be finite n by k')
    violations = np.maximum(0, -np.diff(raw, axis=1))
    return {'crossed': np.any(violations > 0, axis=1),
            'pair_violations': np.sum(violations > 0, axis=1),
            'maximum_violation': np.max(violations, axis=1),
            'raw_negative': np.any(raw < 0, axis=1)}


def correct_quantiles(raw, levels):
    """Prediction-only monotone rearrangement, then projection onto count support."""
    q = validate_levels(levels)
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(q) or not np.all(np.isfinite(raw)):
        raise ValueError('raw predictions must have one finite column per level')
    return np.maximum(0, np.sort(raw, axis=1))


def interval_score(y, lower, upper, alpha):
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('interval miscoverage must lie in (0,1)')
    y, lower, upper = np.broadcast_arrays(*map(lambda a: np.asarray(a, dtype=float), (y, lower, upper)))
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError('nonfinite interval input')
    if np.any(lower > upper):
        raise ValueError('interval endpoints cross')
    return upper-lower + (2/alpha)*(lower-y)* (y < lower) + (2/alpha)*(y-upper)*(y > upper)


def evaluate(y, raw, levels=(.05,.5,.95), alpha=.1):
    q = validate_levels(levels)
    if len(q)!=3 or not np.allclose(q,[alpha/2,.5,1-alpha/2],rtol=0,atol=1e-12):
        raise ValueError('primary interval requires lower/median/upper matching alpha')
    y=np.asarray(y,dtype=float)
    raw=np.asarray(raw,dtype=float)
    if y.ndim!=1 or not len(y) or raw.shape!=(len(y),len(q)) or not np.all(np.isfinite(y)):
        raise ValueError('nonempty aligned finite observations required')
    corrected=correct_quantiles(raw,q)
    l,m,u=corrected.T
    covered=(l<=y)&(y<=u); low=y<l;high=y>u
    if not np.all(covered.astype(int)+low.astype(int)+high.astype(int)==1):
        raise AssertionError('miss rates do not reconcile')
    audit=crossing_audit(raw)
    return dict(n=len(y), raw_pinball={str(t):float(pinball(y,raw[:,j],t).mean()) for j,t in enumerate(q)},
                pinball={str(t):float(pinball(y,corrected[:,j],t).mean()) for j,t in enumerate(q)},
                median_mae=float(np.mean(np.abs(y-m))), median_rmse=float(np.sqrt(np.mean((y-m)**2))),
                median_bias_prediction_minus_actual=float(np.mean(m-y)),
                coverage=float(np.mean(covered)), lower_miss=float(np.mean(low)), upper_miss=float(np.mean(high)),
                mean_width=float(np.mean(u-l)), median_width=float(np.median(u-l)),
                width_q10=float(np.quantile(u-l,.1)), width_q90=float(np.quantile(u-l,.9)),
                zero_width_rate=float(np.mean(u==l)), mean_interval_score=float(np.mean(interval_score(y,l,u,alpha))),
                crossing_rate=float(np.mean(audit['crossed'])),
                raw_negative_rate=float(np.mean(audit['raw_negative'])),
                quantile_reliability={str(t):{'less':float(np.mean(y<corrected[:,j])), 'less_equal':float(np.mean(y<=corrected[:,j]))} for j,t in enumerate(q)})

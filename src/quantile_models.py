"""Fold-local quantile pipelines. No target-hour observed weather is accepted here."""
from __future__ import annotations
import warnings
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import QuantileRegressor
from sklearn.ensemble import GradientBoostingRegressor
from .quantile_metrics import validate_levels,correct_quantiles
from .features import features

LEVELS=(.05,.5,.95)
PARAMS=dict(n_estimators=200,learning_rate=.05,max_depth=3,min_samples_leaf=20,
            subsample=1.0,random_state=42,n_iter_no_change=None)


def make_estimator(family, tau, params, seed=42):
    if not 0 < tau < 1: raise ValueError('invalid tau')
    if family=='linear':
        return make_pipeline(StandardScaler(), QuantileRegressor(quantile=tau, alpha=float(params['l1_alpha']), solver='highs', fit_intercept=True))
    if family=='boost':
        return make_pipeline(StandardScaler(), GradientBoostingRegressor(loss='quantile', alpha=tau,
            n_estimators=int(params['n_estimators']),learning_rate=float(params['learning_rate']),
            max_depth=int(params['max_depth']),min_samples_leaf=int(params['min_samples_leaf']),
            subsample=1.0,random_state=seed,n_iter_no_change=None))
    raise ValueError(f'unknown family: {family}')


def fit_triplet(X,y,family,params,levels=(.05,.5,.95),seed=42):
    q=validate_levels(levels);X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float)
    if X.ndim!=2 or len(X)!=len(y) or not len(y) or not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
        raise ValueError('training data must be aligned finite nonempty arrays')
    models={};warnings_by_level={}
    for tau in q:
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter('always')
            model=make_estimator(family,float(tau),params,seed).fit(X,y)
        models[float(tau)]=model
        warnings_by_level[str(tau)]=[str(w.message) for w in records]
    return models,warnings_by_level


def predict_quantiles(models,X,levels=(.05,.5,.95)):
    q=validate_levels(levels);X=np.asarray(X,dtype=float)
    if X.ndim!=2 or not np.all(np.isfinite(X)):raise ValueError('finite 2D features required')
    if set(models)!={float(t) for t in q}:raise ValueError('model levels mismatch')
    raw=np.column_stack([models[float(t)].predict(X) for t in q])
    return raw,correct_quantiles(raw,q)


def predict_interval(models,X,levels=(.05,.5,.95)):
    raw,corr=predict_quantiles(models,X,levels)
    if len(levels)!=3:raise ValueError('primary interface expects lower, median, upper')
    return dict(raw=raw,quantiles=corr,lower=corr[:,0],median=corr[:,1],upper=corr[:,2])


def fit_quantiles(examples):
    """Fit the originally selected Phase 4 scaled booster on development rows."""
    X=np.asarray([v for _,_,v in examples],dtype=float)
    y=np.asarray([target for _,target,_ in examples],dtype=float)
    models,_=fit_triplet(X,y,'boost',
        {k:PARAMS[k] for k in ('n_estimators','learning_rate','max_depth','min_samples_leaf')},
        LEVELS,seed=42)
    return [models[level] for level in LEVELS]


def forecast(models,t,history):
    """Return raw and Phase 4 corrected quantiles from origin-safe features."""
    vector,status=features(t,history)
    if vector is None:return None,None,status
    raw=np.array([m.predict(np.asarray(vector,dtype=float).reshape(1,-1))[0] for m in models])
    return raw,correct_quantiles(raw.reshape(1,-1),LEVELS)[0],'ok'

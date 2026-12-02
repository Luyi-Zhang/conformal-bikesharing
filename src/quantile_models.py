"""Rebuild the frozen Phase 4 selected quantile recipe from development only."""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from src.features import features

LEVELS=(.05,.5,.95)
PARAMS=dict(n_estimators=200,learning_rate=.05,max_depth=3,min_samples_leaf=20,
            subsample=1.0,random_state=42,n_iter_no_change=None)

def fit_quantiles(examples):
    x=np.asarray([v for _,y,v in examples],dtype=float)
    y=np.asarray([y for _,y,v in examples],dtype=float)
    if x.ndim!=2 or x.shape[1]!=11 or not len(x) or not np.all(np.isfinite(x)): raise ValueError("training matrix")
    return [GradientBoostingRegressor(loss="quantile",alpha=q,**PARAMS).fit(x,y) for q in LEVELS]

def forecast(models, t, history):
    v,status=features(t,history)
    if v is None: return None,None,status
    raw=np.array([m.predict(np.asarray(v,dtype=float).reshape(1,-1))[0] for m in models])
    fixed=np.maximum(0,np.sort(raw))
    return raw,fixed,"ok"

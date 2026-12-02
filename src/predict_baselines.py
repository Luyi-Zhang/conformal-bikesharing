"""Frozen Phase 4 prediction interface. Caller supplies only observed, released history."""
from datetime import timedelta
from src.features import features,origin

def predict_at(t,history,candidate,models):
    if candidate.startswith('seasonal_'):
        k=int(candidate.split('_')[1]);ref=t-timedelta(hours=k)
        if ref>origin(t):return None,'not_released'
        if ref not in history:return None,f'lag_{k}_missing'
        return float(history[ref]),'ok'
    if candidate not in models:raise KeyError(candidate)
    vector,status=features(t,history)
    if vector is None:return None,status
    spec=models[candidate]
    x=[1.]+[(v-m)/s for v,m,s in zip(vector,spec['means'],spec['scales'])]
    if spec['kind']=='linear':raw=sum(v*b for v,b in zip(x,spec['coefficients']))
    else:
        from src.baseline_models import tree_predict
        raw=spec['intercept']+spec['learning_rate']*sum(tree_predict(tree,x) for tree in spec['trees'])
    return max(0.,raw),'ok'

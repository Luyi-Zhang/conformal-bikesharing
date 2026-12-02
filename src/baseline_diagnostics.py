"""Development-only aggregate diagnostics and vector figures."""
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from src.eda import svg,BLUE,ORANGE,GREEN,GREY
from src.baseline_models import metrics

def read(path):
    with open(path,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def write(path,rows):
    if rows:
        with open(path,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root):
    root=Path(root);out=root/'results/baselines';fig=root/'figures/baselines';fig.mkdir(parents=True,exist_ok=True)
    compare=read(out/'model_comparison.csv'); fold=read(out/'fold_metrics.csv'); rows=read(out/'development_oof_predictions.csv')
    ids=list(dict.fromkeys(r['candidate'] for r in rows)); colors=[BLUE,ORANGE,GREEN,GREY]
    grouped=defaultdict(list)
    for r in rows:grouped[r['candidate']].append(r)
    svg(fig/'01_model_performance.svg','Development validation: common targets','Selected baseline','MAE (rentals per recorded hour)',[(cid,[(i,float(next(r['mae'] for r in compare if r['candidate']==cid)))],colors[i]) for i,cid in enumerate(ids)],'bar',xticks=[(i,cid) for i,cid in enumerate(ids)],notes='3 expanding folds | 1,952 shared eligible targets | lower is better')
    svg(fig/'02_fold_performance.svg','Validation MAE varies by fold','Fold index','MAE (rentals per recorded hour)',[(cid,[(i+1,float(next(r['mae'] for r in fold if r['candidate']==cid and r['fold']==f'fold_{i+1}'))) for i in range(3)],colors[j]) for j,cid in enumerate(ids)],xticks=[(1,'Dec 24–Jan 21'),(2,'Jan 21–Feb 18'),(3,'Feb 18–Mar 17')],notes='Fold counts: 672, 634, 646; chronological validation only')
    for cid in ids:
        for r in grouped[cid]:
            r['y']=float(r['y']);r['prediction']=float(r['prediction']);r['raw_prediction']=float(r['raw_prediction']);r['residual']=float(r['residual'])
    svg(fig/'03_actual_vs_predicted.svg','Development out-of-fold predictions','Actual rentals per recorded hour','Predicted rentals per recorded hour',[(cid,[(r['y'],r['prediction']) for r in grouped[cid]],colors[j]) for j,cid in enumerate(ids)],'scatter',notes='Same common targets; scatter sampled for display')
    first='fold_1';ordered=[r for r in grouped[ids[0]] if r['fold']==first][:72];keys=[r['timestamp'] for r in ordered]
    series=[('Actual',[(i,r['y']) for i,r in enumerate(ordered)],GREY)]
    for j,cid in enumerate(ids):
        table={r['timestamp']:r['prediction'] for r in grouped[cid] if r['fold']==first}
        series.append((cid,[(i,table[k]) for i,k in enumerate(keys)],colors[j]))
    svg(fig/'04_forecast_trace.svg','First 72 eligible validation hours','Hours since first fold target','Rentals per recorded hour',series,notes='Predeclared first 72 eligible targets of fold 1; no interval selected using scores')
    ridge=[r for r in compare if r['candidate'].startswith('ridge_')]
    svg(fig/'05_ridge_regularization.svg','Ridge validation error by alpha','Alpha (log10)','MAE (rentals per recorded hour)',[('Validation',[(__import__('math').log10(float(r['candidate'].split('_')[1])),float(r['mae'])) for r in ridge],BLUE)],notes='Pooled development folds; alpha penalizes sum of squared errors')
    boost=[r for r in compare if r['candidate'].startswith('boost_')]
    svg(fig/'06_boosting_complexity.svg','Boosting validation error by stages','Number of regression trees','MAE (rentals per recorded hour)',[('Validation',[(int(r['candidate'].split('_')[1]),float(r['mae'])) for r in boost],BLUE)],notes='Fixed depth 2, learning rate 0.1; offline reference implementation')
    subgroup=[]
    for cid in ids:
        for typ,fn in [('hour',lambda t:t.hour),('weekend',lambda t:int(t.weekday()>=5)),('month',lambda t:t.month),('fold',lambda t:None)]:
            groups=defaultdict(list)
            for r in grouped[cid]:
                t=datetime.fromisoformat(r['timestamp']);key=r['fold'] if typ=='fold' else fn(t);groups[key].append(r)
            for key,sub in sorted(groups.items()):
                m=metrics([r['y'] for r in sub],[r['raw_prediction'] for r in sub])
                subgroup.append(dict(candidate=cid,group_type=typ,group_value=key,**m))
    write(out/'subgroup_metrics.csv',subgroup)
    selected=ids[-1]; hourly=[r for r in subgroup if r['candidate']==selected and r['group_type']=='hour']
    svg(fig/'07_error_by_hour.svg','Selected boosting error by recorded hour','Recorded hour','MAE (rentals per recorded hour)',[('Boosting',[(int(r['group_value']),r['mae']) for r in hourly],BLUE)],xticks=[(h,str(h)) for h in range(0,24,3)],notes='Descriptive, development out-of-fold; n per hour in subgroup_metrics.csv')
    # Exact-key residual pairs inside each fold only; skips gaps instead of bridging them.
    ac=[]
    for cid in ids:
        for lag in (1,24,168):
            vals=[]
            for f in ('fold_1','fold_2','fold_3'):
                d={datetime.fromisoformat(r['timestamp']):r['residual'] for r in grouped[cid] if r['fold']==f}
                from datetime import timedelta
                vals += [(v,d[t-timedelta(hours=lag)]) for t,v in d.items() if t-timedelta(hours=lag) in d]
            if len(vals)>2:
                a,b=zip(*vals); ma=sum(a)/len(a);mb=sum(b)/len(b)
                denom=(sum((v-ma)**2 for v in a)*sum((v-mb)**2 for v in b))**.5
                corr=sum((v-ma)*(w-mb) for v,w in vals)/denom if denom else None
                ac.append(dict(candidate=cid,lag_recorded_hours=lag,n_pairs=len(vals),pearson=corr))
    # Fixed 7-day windows from the first validation target, not chosen by error.
    from datetime import timedelta
    base=min(datetime.fromisoformat(r['timestamp']) for r in grouped[ids[0]])
    windows=defaultdict(list)
    for r in grouped[selected]:
        k=(datetime.fromisoformat(r['timestamp'])-base).days//7
        windows[k].append(r)
    change=[(k,metrics([r['y'] for r in group],[r['raw_prediction'] for r in group])['mae']) for k,group in sorted(windows.items())]
    svg(fig/'09_error_over_time.svg','Selected boost error over fixed time blocks','Consecutive 7-day validation window','MAE (rentals per recorded hour)',[('Boosting',change,BLUE)],notes='Development out-of-fold; partial windows possible; no smoothing')
    folds=read(out/'fold_manifest.csv'); design=[]
    for i,r in enumerate(folds):
        start=datetime.fromisoformat(r['validation_start']);end=datetime.fromisoformat(r['validation_end_exclusive'])
        design.append((i+1,(end-start).days))
    svg(fig/'10_temporal_validation_design.svg','Chronological development validation blocks','Fold number','Validation duration (recorded days)',[('Validation',design,BLUE)],'bar',xticks=[(i,f'Fold {i}') for i in range(1,4)],notes='28-day blocks; expanding train prefixes and exact boundaries in fold_manifest.csv')
    write(out/'residual_lag_correlations.csv',ac)
    svg(fig/'08_residual_dependence.svg','Exact-offset residual correlations','Recorded-clock offset','Pearson correlation',[(cid,[(r['lag_recorded_hours'],r['pearson']) for r in ac if r['candidate']==cid],colors[j]) for j,cid in enumerate(ids)],notes='Within-fold exact matches only; pair counts in residual_lag_correlations.csv')
if __name__=='__main__':run(Path.cwd())

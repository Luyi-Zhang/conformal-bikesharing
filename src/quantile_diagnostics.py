"""Development-only interval diagnostics from selected OOF predictions."""
import csv,json
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .quantile_metrics import evaluate


def read(path):
    with open(path,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def write(path,rows):
    if rows:
        with open(path,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(fig,path):fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)
def met(rows):
    y=np.array([float(r['y']) for r in rows]);raw=np.array([[float(r[k]) for k in ('raw_q05','raw_q50','raw_q95')] for r in rows])
    return evaluate(y,raw)

def run(root):
    root=Path(root);res=root/'results/quantile_regression';fig=root/'figures/quantile_regression';fig.mkdir(parents=True,exist_ok=True)
    rows=read(res/'development_oof_predictions.csv');cfg=json.loads((root/'configs/phase4_quantiles.json').read_text());cmp=json.loads((res/'quantile_model_comparison.json').read_text());family_ids=cmp['selected']
    by_family={f:[r for r in rows if r['family']==f] for f in ('linear','boost')};n=len(by_family['linear']);assert n==len(by_family['boost'])
    # 2. Chronological validation design.
    fold=read(res/'fold_manifest.csv');fig0,ax=plt.subplots(figsize=(9,3.4))
    for j,r in enumerate(fold):
        start=datetime.fromisoformat(r['validation_start']);end=datetime.fromisoformat(r['validation_end_exclusive'])
        ax.barh(j, (end-start).days,left=(start-datetime(2015,1,4)).days,height=.5,color='#2563eb')
    ax.set(yticks=range(3),yticklabels=[r['fold']+' (n='+r['common_n']+')' for r in fold],xlabel='Days since first development record',title='Three chronological development validation blocks');save(fig0,fig/'02_fold_timeline.png')
    # 3. The first 72 hours of the first fold, fixed before viewing outcomes.
    fig0,axs=plt.subplots(2,1,figsize=(10,6),sharex=True)
    for ax,f in zip(axs,('linear','boost')):
        subset=[r for r in by_family[f] if r['fold']=='fold_1']
        first=datetime.fromisoformat(fold[0]['validation_start']);points={datetime.fromisoformat(r['target_timestamp']):r for r in subset}
        times=[first+timedelta(hours=j) for j in range(72)]
        def arr(key):return np.array([float(points[t][key]) if t in points else np.nan for t in times])
        h=np.arange(72);ax.plot(h,arr('y'),lw=1,label='Actual',color='#111827');ax.plot(h,arr('q50'),lw=1,label='Median',color='#2563eb');ax.fill_between(h,arr('q05'),arr('q95'),alpha=.22,color='#2563eb',label='Raw quantile interval, postprocessed')
        ax.set(title=f.capitalize(),ylabel='Hourly rentals');ax.legend(loc='upper left',fontsize=8)
    axs[-1].set_xlabel('Recorded hours from first validation origin');save(fig0,fig/'03_predeclared_forecast_trace.png')
    # 4. Pinball by family and quantile.
    fig0,ax=plt.subplots(figsize=(7,4));x=np.arange(3);w=.34
    for i,f in enumerate(('linear','boost')):
        values=[met(by_family[f])['pinball'][str(t)] for t in (.05,.5,.95)]
        ax.bar(x+(i-.5)*w,values,width=w,label=f)
    ax.set(xticks=x,xticklabels=['0.05','0.50','0.95'],xlabel='Quantile level',ylabel='Mean pinball loss (rental units)',title='Development OOF pinball loss');ax.legend();save(fig0,fig/'04_pinball_by_level.png')
    # 5. Fold coverage / width / score on separate axes.
    fig0,axs=plt.subplots(1,3,figsize=(12,3.8));labels=('coverage','mean_width','mean_interval_score')
    for j,key in enumerate(labels):
        for i,f in enumerate(('linear','boost')):
            vals=[met([r for r in by_family[f] if r['fold']==fd['fold']])[key] for fd in fold]
            axs[j].plot(range(1,4),vals,marker='o',label=f)
        axs[j].set(xlabel='Fold',title=key.replace('_',' ').title());axs[j].grid(alpha=.2)
    axs[0].axhline(.9,ls='--',color='gray',label='Nominal 0.90');axs[0].set_ylim(0,1);axs[0].legend(fontsize=7);axs[2].legend(fontsize=7);save(fig0,fig/'05_fold_interval_metrics.png')
    # 6. Tie-aware quantile reliability and crossing audit.
    fig0,axs=plt.subplots(1,2,figsize=(10,4))
    for f in ('linear','boost'):
        r=met(by_family[f]);q=[.05,.5,.95]
        axs[0].plot(q,[r['quantile_reliability'][str(t)]['less'] for t in q],marker='o',label=f+' P(Y<q)')
        axs[0].plot(q,[r['quantile_reliability'][str(t)]['less_equal'] for t in q],marker='x',ls=':',label=f+' P(Y≤q)')
    axs[0].plot([0,1],[0,1],ls='--',color='gray');axs[0].set(xlabel='τ',ylabel='Empirical fraction',title='Quantile reliability (ties shown)');axs[0].legend(fontsize=7)
    axs[1].bar(['linear crossing','boost crossing','linear negative','boost negative'],[met(by_family[f])[key] for key in ('crossing_rate','raw_negative_rate') for f in ('linear','boost')]);axs[1].tick_params(axis='x',labelrotation=35);axs[1].set(ylabel='Fraction',title='Raw prediction audit');save(fig0,fig/'06_reliability_crossing.png')
    # 7. Groups are predeclared; all groups retained with sparse flag.
    subgroup=[]
    for family,part in by_family.items():
        for typ,fn in [('hour',lambda r:datetime.fromisoformat(r['target_timestamp']).hour),('weekend',lambda r:int(datetime.fromisoformat(r['target_timestamp']).weekday()>=5)),('month',lambda r:datetime.fromisoformat(r['target_timestamp']).month)]:
            groups=defaultdict(list)
            for r in part:groups[fn(r)].append(r)
            for value,group in sorted(groups.items()):
                m=met(group)
                subgroup.append(dict(family=family,group_type=typ,group_value=value,n=len(group),sparse=len(group)<cfg['minimum_descriptive_group_n'],coverage=m['coverage'],lower_miss=m['lower_miss'],upper_miss=m['upper_miss'],mean_width=m['mean_width'],interval_score=m['mean_interval_score']))
    write(res/'subgroup_metrics.csv',subgroup)
    fig0,axs=plt.subplots(2,1,figsize=(9,6),sharex=True)
    for f in ('linear','boost'):
        h=[r for r in subgroup if r['family']==f and r['group_type']=='hour']
        axs[0].plot([int(r['group_value']) for r in h],[r['coverage'] for r in h],label=f,marker='.',lw=1)
        axs[1].plot([int(r['group_value']) for r in h],[r['mean_width'] for r in h],label=f,marker='.',lw=1)
    axs[0].axhline(.9,ls='--',color='gray');axs[0].set(ylabel='PICP',title='Development coverage by recorded hour');axs[1].set(xlabel='Recorded hour',ylabel='Mean width (rentals)',title='Interval width');axs[0].legend();save(fig0,fig/'07_hour_subgroups.png')
    # 8. Median bins are determined by predeclared fixed width of 200 counts.
    binrows=[]
    for f,part in by_family.items():
        groups=defaultdict(list)
        for r in part:groups[int(float(r['q50'])//200)*200].append(r)
        for k,group in sorted(groups.items()):
            m=met(group);binrows.append(dict(family=f,median_bin_start=k,n=len(group),sparse=len(group)<30,coverage=m['coverage'],width=m['mean_width']))
    write(res/'median_bin_diagnostics.csv',binrows)
    fig0,ax=plt.subplots(figsize=(8,4))
    for f in ('linear','boost'):
        a=[r for r in binrows if r['family']==f and not r['sparse']];ax.plot([r['median_bin_start'] for r in a],[r['width'] for r in a],marker='o',label=f)
    ax.set(xlabel='Forecast median bin lower edge (rentals; width 200)',ylabel='Mean interval width (rentals)',title='Width versus forecast demand regime');ax.legend();save(fig0,fig/'08_width_by_forecast_median.png')
    # 9. Nonoverlapping fixed seven-day recorded-clock windows; incomplete windows retained.
    start=datetime.fromisoformat(fold[0]['validation_start']);window=[]
    for f,part in by_family.items():
        groups=defaultdict(list)
        for r in part:groups[(datetime.fromisoformat(r['target_timestamp'])-start).days//7].append(r)
        for k,group in sorted(groups.items()):
            m=met(group);window.append(dict(family=f,window=k,n=len(group),coverage=m['coverage'],width=m['mean_width'],interval_score=m['mean_interval_score']))
    write(res/'temporal_windows.csv',window)
    fig0,axs=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for f in ('linear','boost'):
        a=[r for r in window if r['family']==f]
        for i,key in enumerate(('coverage','width','interval_score')):axs[i].plot([r['window'] for r in a],[r[key] for r in a],marker='.',label=f)
    axs[0].axhline(.9,ls='--',color='gray');axs[0].set_ylabel('Coverage');axs[1].set_ylabel('Width');axs[2].set(xlabel='Fixed 7-day window index',ylabel='Interval score');axs[0].legend();save(fig0,fig/'09_time_windows.png')
    # 10. Exact-key within-fold residual and miss-indicator correlations.
    ac=[]
    for f,part in by_family.items():
        for lag in (1,24,168):
            for typ,fun in [('median_residual',lambda r:float(r['y'])-float(r['q50'])),('miss_indicator',lambda r:0.0 if r['covered']=='True' else 1.0)]:
                pairs=[]
                for fid in ('fold_1','fold_2','fold_3'):
                    d={datetime.fromisoformat(r['target_timestamp']):float(fun(r)) for r in part if r['fold']==fid}
                    pairs += [(v,d[t-timedelta(hours=lag)]) for t,v in d.items() if t-timedelta(hours=lag) in d]
                a,b=np.asarray(pairs).T if pairs else (np.array([]),np.array([]))
                correlation=float(np.corrcoef(a,b)[0,1]) if len(a)>2 and np.std(a)>0 and np.std(b)>0 else None
                ac.append(dict(family=f,kind=typ,recorded_lag=lag,n_pairs=len(pairs),pearson=correlation))
    write(res/'exact_lag_dependence.csv',ac)
    fig0,ax=plt.subplots(figsize=(7,4))
    for f in ('linear','boost'):
        a=[r for r in ac if r['family']==f and r['kind']=='median_residual'];ax.plot([r['recorded_lag'] for r in a],[r['pearson'] for r in a],marker='o',label=f)
    ax.set(xlabel='Exact recorded-clock offset',ylabel='Pearson correlation',title='Within-fold median residual dependence');ax.legend();save(fig0,fig/'10_exact_lag_dependence.png')
if __name__=='__main__':run(Path.cwd())

"""Produce individual availability and feature provenance without reserved outcomes."""
import csv,json
from pathlib import Path
from datetime import timedelta
from src.features import load_development,lookup,features,NAMES
from src.temporal_validation import folds
from src.baseline_models import metrics

def write(path,rows):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root):
    root=Path(root);cfg=json.loads((root/'configs/phase3_baselines.json').read_text());rows=load_development(root/'data/processed/london_cleaned.csv',cfg['development_end_exclusive']);hist=lookup(rows)
    valid=[(t,y) for t,y in rows if any(start<=t<end for _,start,end in folds(cfg['development_end_exclusive']))]
    all_n=len(valid);out=[]
    for lag in (24,168):
        pairs=[(y,hist[t-timedelta(hours=lag)]) for t,y in valid if t-timedelta(hours=lag) in hist]
        out.append(dict(candidate=f'seasonal_{lag}',scope='individual',eligible_targets=all_n,prediction_count=len(pairs),coverage=len(pairs)/all_n,**metrics([a for a,b in pairs],[b for a,b in pairs])))
    with open(root/'results/baselines/model_comparison.csv',newline='') as f:common=list(csv.DictReader(f))
    for r in common:
        if r['candidate'] in ('ols','ridge_10.0','boost_80_2'):
            out.append(dict(candidate=r['candidate'],scope='individual',eligible_targets=all_n,prediction_count=r['n'],coverage=int(r['n'])/all_n,n=r['n'],mae=r['mae'],rmse=r['rmse'],bias=r['bias'],negative_raw=r['negative_raw']))
    write(root/'results/baselines/individual_availability.csv',out)
    prov=[]
    for j,name in enumerate(NAMES):
        prov.append(dict(name=name,source='historical released demand' if j<4 else 'recorded target label',reference='t-'+str((1,24,168)[j]) if j<3 else 'complete [t-24,t-1]' if j==3 else 'known calendar label',earliest_availability='at or before assumed t-1 origin' if j<4 else 'before issuance',encoding='fold training z-score' if j<4 else 'fixed cyclic/indicator then fold z-score',missingness='ineligible if any missing key' if j<4 else 'deterministic',primary=True))
    write(root/'results/baselines/feature_availability.csv',prov)
if __name__=='__main__':run(Path.cwd())

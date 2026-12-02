"""Validate actual Phase 4 artifacts without opening reserved outcomes."""
import csv,hashlib,json,platform
from collections import Counter
from pathlib import Path
import numpy as np
from .quantile_metrics import evaluate
from .run_quantile_regression import preflight
from .features import load_development,lookup
from .predict_quantile_interval import load_frozen_models,predict_at

def rows(path):
    with open(path,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def run(root):
    root=Path(root);cfg=json.loads((root/'configs/phase4_quantiles.json').read_text());previous,split,hashes=preflight(root,cfg)
    out=root/'results/quantile_regression';fold=rows(out/'fold_manifest.csv');elig=rows(out/'evaluation_eligibility.csv');oof=rows(out/'development_oof_predictions.csv');comparison=json.loads((out/'quantile_model_comparison.json').read_text());search=rows(out/'hyperparameter_search.csv')
    assert len(search)==30 and all(r['status']=='ok' for r in search)
    assert [int(r['common_n']) for r in fold]==[672,634,646]
    assert len(elig)==2008 and sum(r['common_eligible']=='True' for r in elig)==1952
    assert len(oof)==3904 and all(r['target_timestamp']<previous['development_end_exclusive'] for r in oof)
    assert len({(r['family'],r['fold'],r['target_timestamp']) for r in oof})==len(oof)
    per={family:[r for r in oof if r['family']==family] for family in ('linear','boost')}
    assert [(r['fold'],r['target_timestamp'],r['forecast_origin'],r['y']) for r in per['linear']]==[(r['fold'],r['target_timestamp'],r['forecast_origin'],r['y']) for r in per['boost']]
    for family,subset in per.items():
        y=np.asarray([float(r['y']) for r in subset]);raw=np.asarray([[float(r[k]) for k in ('raw_q05','raw_q50','raw_q95')] for r in subset]);m=evaluate(y,raw)
        selected=next(x for x in comparison['all_candidates'] if x['candidate']==comparison['selected'][family])
        assert abs(m['mean_interval_score']-selected['mean_interval_score'])<1e-9
        assert abs(m['coverage']-selected['coverage'])<1e-12
        assert all(float(r['q05'])<=float(r['q50'])<=float(r['q95']) for r in subset)
        assert all(float(r['q05'])>=0 for r in subset)
    manifest=json.loads((out/'final_quantile_model_manifest.json').read_text())
    assert manifest['config_sha256']==hashlib.sha256((root/'configs/phase4_quantiles.json').read_bytes()).hexdigest()
    assert manifest['last_train_label']<'2016-03-16 23:00:00'
    dev=load_development(root/'data/processed/london_cleaned.csv',previous['development_end_exclusive']);history=lookup(dev)
    from datetime import datetime
    t=datetime(2016,3,16,20)
    for family in ('linear','boost'):
        m,models=load_frozen_models(root,family)
        a=predict_at(t,history,m,models,family);b=predict_at(t,history,m,models,family)
        assert a==b and a['eligibility_status']=='ok' and 0<=a['lower']<=a['median']<=a['upper']
    charts=list((root/'figures/quantile_regression').glob('*.png'));assert len(charts)==10 and all(p.stat().st_size>1000 for p in charts)
    return dict(passed=True,tests='integration assertions: hashes, folds, common keys, pooled metrics, order, trusted model checksums, inference determinism, figures',input_hashes=hashes,candidates=len(search),selected=comparison['selected'],n_common=1952,n_oof=len(oof),figures=len(charts))
if __name__=='__main__':print(json.dumps(run(Path.cwd()),indent=2))

"""Reproducible development-only conditional quantile experiment.

From the project root: python -m src.run_quantile_regression --config configs/phase4_quantiles.json
"""
from __future__ import annotations
import argparse,csv,hashlib,json,platform,time,traceback
from datetime import datetime
from pathlib import Path
import joblib,numpy as np,scipy,sklearn
from .features import load_development,lookup,features,origin,NAMES
from .temporal_validation import folds,released_train
from .quantile_models import fit_triplet,predict_quantiles
from .quantile_metrics import evaluate,crossing_audit,pinball


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path,rows):
    if not rows:return
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def preflight(root,cfg):
    if cfg.get('status')!='FROZEN_BEFORE_SCORING':raise ValueError('configuration is not frozen')
    p3=root/'configs/phase3_baselines.json'; processed=root/'data/processed/london_cleaned.csv';raw=root/'data/raw/london_merged.csv';split=root/'results/eda/split_manifest.json'
    expected=cfg['input_hashes'];actual={str(p.relative_to(root)):sha(p) for p in (p3,processed,raw,split)}
    if expected!=actual:raise ValueError(f'Phase 2/3 input hash mismatch: {actual}')
    previous=json.loads(p3.read_text());manifest=json.loads(split.read_text())
    if any(actual[k]!=previous[v] for k,v in [('data/raw/london_merged.csv','source_sha256'),('data/processed/london_cleaned.csv','data_sha256'),('results/eda/split_manifest.json','split_sha256')]):raise ValueError('Phase 3 hashes disagree')
    if manifest['intervals'][0]['end_exclusive']!=previous['development_end_exclusive'] or previous['features']!=NAMES:raise ValueError('incompatible Phase 3 contract')
    expected_folds=cfg['folds']
    actual_folds=[dict(id=fid,validation_start=str(start),validation_end_exclusive=str(end)) for fid,start,end in folds(previous['development_end_exclusive'])]
    if expected_folds!=actual_folds:raise ValueError('folds do not match frozen Phase 3 boundaries')
    return previous,manifest,actual

def candidate_specs(cfg):
    return [('linear',f'linear_{i:02}',p) for i,p in enumerate(cfg['linear_candidates'])]+[('boost',f'boost_{i:02}',p) for i,p in enumerate(cfg['boost_candidates'])]

def run(root,cfg_path):
    root=Path(root);cfg=json.loads((root/cfg_path).read_text());previous,split,hashes=preflight(root,cfg)
    levels=tuple(cfg['quantiles']);alpha=cfg['nominal_miscoverage']
    rows=load_development(root/'data/processed/london_cleaned.csv',previous['development_end_exclusive']);history=lookup(rows)
    examples=[(t,y,*features(t,history)) for t,y in rows]
    fold_data=[];fold_manifest=[];eligibility=[]
    for fid,start,end in folds(previous['development_end_exclusive']):
        train=[(t,y,v) for t,y,v,status in examples if v is not None and released_train(t,start)]
        val=[(t,y,v) for t,y,v,status in examples if start<=t<end and v is not None]
        if not train or not val:raise ValueError(f'empty fold {fid}')
        if any(t>=origin(start) for t,y,v in train):raise AssertionError('training label not released')
        for t,y,v,status in examples:
            if start<=t<end:eligibility.append(dict(fold=fid,target_timestamp=str(t),forecast_origin=str(origin(t)),common_eligible=v is not None,reason=status))
        fold_data.append((fid,train,val));fold_manifest.append(dict(fold=fid,train_start=str(train[0][0]),latest_train_label=str(train[-1][0]),first_validation_origin=str(origin(start)),validation_start=str(start),validation_end_exclusive=str(end),common_n=len(val),all_n=sum(start<=t<end for t,y in rows)))
    keys={(fid,str(t)) for fid,train,val in fold_data for t,y,v in val}
    if len(keys)!=sum(len(val) for _,_,val in fold_data):raise ValueError('duplicate OOF target key')
    if cfg.get('expected_prior_common_n') and len(keys)!=cfg['expected_prior_common_n']:raise ValueError('Phase 3 common target count differs')
    out=root/'results/quantile_regression';out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'fold_manifest.csv',fold_manifest);write_csv(out/'evaluation_eligibility.csv',eligibility)
    (out/'input_manifest.json').write_text(json.dumps(dict(input_hashes=hashes,config_sha256=sha(root/cfg_path),time_semantics=previous['time_basis'],forecast=previous['forecast'],phase3_config_sha256=sha(root/'configs/phase3_baselines.json'),prior_test_exposure=split['prior_test_exposure'],environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)),indent=2)+'\n')
    search=[];candidate_preds={};summary=[]
    for family,cid,params in candidate_specs(cfg):
        preds=[];failed=False
        for fid,train,val in fold_data:
            X=np.asarray([v for t,y,v in train]);y=np.asarray([y for t,y,v in train]);V=np.asarray([v for t,y,v in val]);target=np.asarray([y for t,y,v in val])
            started=time.perf_counter()
            try:
                models,warnings=fit_triplet(X,y,family,params,levels,seed=cfg['seed'])
                raw,corrected=predict_quantiles(models,V,levels)
                train_raw,train_corr=predict_quantiles(models,X,levels)
                met=evaluate(target,raw,levels,alpha);train_met=evaluate(y,train_raw,levels,alpha)
                record=dict(candidate=cid,family=family,fold=fid,parameters=json.dumps(params,sort_keys=True),levels=json.dumps(levels),n=len(val),interval_score=met['mean_interval_score'],training_interval_score=train_met['mean_interval_score'],median_pinball=met['pinball'][str(levels[1])],crossing_rate=met['crossing_rate'],fit_predict_seconds=time.perf_counter()-started,warnings=json.dumps(warnings),status='ok',failure='')
                search.append(record)
                audit=crossing_audit(raw)
                for j,((t,yy,v),r,c) in enumerate(zip(val,raw,corrected)):
                    preds.append(dict(candidate=cid,family=family,fold=fid,target_timestamp=str(t),forecast_origin=str(origin(t)),y=yy,raw_q05=r[0],raw_q50=r[1],raw_q95=r[2],q05=c[0],q50=c[1],q95=c[2],raw_crossing=bool(audit['crossed'][j]),raw_negative=bool(audit['raw_negative'][j]),lower=c[0],median=c[1],upper=c[2],width=c[2]-c[0],covered=c[0]<=yy<=c[2],lower_miss=yy<c[0],upper_miss=yy>c[2],common=True))
            except Exception as e:
                failed=True
                search.append(dict(candidate=cid,family=family,fold=fid,parameters=json.dumps(params,sort_keys=True),levels=json.dumps(levels),n=0,interval_score='',training_interval_score='',median_pinball='',crossing_rate='',fit_predict_seconds=time.perf_counter()-started,warnings='',status='failed',failure=repr(e)))
                write_csv(out/'hyperparameter_search.csv',search)
                raise RuntimeError(f'{cid}/{fid} failed; partial search log saved') from e
        if not failed:
            if {(p['fold'],p['target_timestamp']) for p in preds}!=keys:raise ValueError('common mask changed across candidates')
            candidate_preds[cid]=preds
            m=evaluate(np.array([p['y'] for p in preds]),np.array([[p['raw_q05'],p['raw_q50'],p['raw_q95']] for p in preds]),levels,alpha)
            summary.append(dict(candidate=cid,family=family,parameters=params,**m))
    # Interval score is additive, pooled across actual OOF rows; stable predeclared tie order.
    selected={family:min((s for s in summary if s['family']==family),key=lambda s:(s['mean_interval_score'],s['candidate'])) for family in ('linear','boost')}
    primary=min(selected,key=lambda family:(selected[family]['mean_interval_score'],0 if family=='linear' else 1))
    selected_preds=[p for family in ('linear','boost') for p in candidate_preds[selected[family]['candidate']]]
    write_csv(out/'hyperparameter_search.csv',search)
    write_csv(out/'development_oof_predictions.csv',selected_preds)
    write_csv(out/'crossing_audit.csv',[dict(family=family,candidate=s['candidate'],n=s['n'],crossing_rate=s['crossing_rate'],raw_negative_rate=s['raw_negative_rate']) for family,s in selected.items()])
    write_csv(out/'fold_metrics.csv',[dict(candidate=r['candidate'],family=r['family'],fold=r['fold'],n=r['n'],interval_score=r['interval_score'],median_pinball=r['median_pinball'],crossing_rate=r['crossing_rate']) for r in search])
    (out/'quantile_model_comparison.json').write_text(json.dumps(dict(all_candidates=summary,selected={f:s['candidate'] for f,s in selected.items()},primary=primary,comparison_scope='same 1952 development OOF keys'),indent=2)+'\n')
    # Full development refit with unchanged conservative boundary purge.
    cal_start=datetime.strptime(previous['development_end_exclusive'],'%Y-%m-%d %H:%M:%S')
    full=[(t,y,v) for t,y,v,status in examples if v is not None and released_train(t,cal_start)]
    X=np.asarray([v for t,y,v in full]);y=np.asarray([y for t,y,v in full])
    frozen={}
    model_dir=out/'local_models';model_dir.mkdir(exist_ok=True)
    for family,s in selected.items():
        models,warnings=fit_triplet(X,y,family,s['parameters'],levels,seed=cfg['seed'])
        paths={}
        for tau,model in models.items():
            path=model_dir/f'{s["candidate"]}_tau{tau:.2f}.joblib';joblib.dump(model,path)
            paths[str(tau)]=dict(local_path=str(path.relative_to(root)),sha256=sha(path))
        frozen[family]=dict(candidate=s['candidate'],parameters=s['parameters'],models=paths,warnings=warnings)
    (out/'final_quantile_model_manifest.json').write_text(json.dumps(dict(frozen=frozen,primary=primary,levels=levels,alpha=alpha,train_n=len(full),last_train_label=str(full[-1][0]),feature_order=NAMES,config_sha256=sha(root/cfg_path),time_semantics=previous['time_basis'],origin_contract=previous['target_and_origin'],postprocess=cfg['postprocess'],model_warning='Load joblib only from this trusted local run with matching checksums and software versions'),indent=2)+'\n')
    print(json.dumps(dict(selected={f:s['candidate'] for f,s in selected.items()},primary=primary,metrics={f:{k:s[k] for k in ('n','coverage','mean_width','mean_interval_score','median_mae')} for f,s in selected.items()}),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/phase4_quantiles.json');args=parser.parse_args()
    run(Path.cwd(),args.config)

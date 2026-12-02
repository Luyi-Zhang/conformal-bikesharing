"""Development-only Phase 3 experiment. Run: python3 -m src.run_baselines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime
from src.features import load_development,lookup,features,origin,NAMES
from src.temporal_validation import folds,released_train
from src.baseline_models import standardize,linear_fit,linear_predict,boost_fit,boost_predict,metrics

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,rows):
    if not rows:return
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(root, config_path):
    root=Path(root); cfg=json.loads((root/config_path).read_text()); data=root/'data/processed/london_cleaned.csv';raw=root/'data/raw/london_merged.csv';split=root/'results/eda/split_manifest.json'
    for path,key in ((data,'data_sha256'),(raw,'source_sha256'),(split,'split_sha256')):
        if sha(path)!=cfg[key]:raise ValueError(f'hash mismatch: {path}')
    manifest=json.loads(split.read_text());assert manifest['intervals'][0]['end_exclusive']==cfg['development_end_exclusive']
    rows=load_development(data,cfg['development_end_exclusive']); history=lookup(rows)
    examples=[]
    for t,y in rows:
        vector,reason=features(t,history)
        examples.append((t,y,vector,reason))
    out=root/'results/baselines';out.mkdir(parents=True,exist_ok=True)
    foldrows=[];elig=[];pred=[];search=[]
    for fid,start,end in folds(cfg['development_end_exclusive']):
        train=[(t,y,v) for t,y,v,r in examples if v is not None and released_train(t,start)]
        valid=[(t,y,v) for t,y,v,r in examples if start<=t<end and v is not None]
        if not train or not valid:raise ValueError('empty training/validation fold')
        # Every validation target is evaluated on the predeclared common set.
        for t,y,v,r in examples:
            if start<=t<end:elig.append(dict(fold=fid,timestamp=str(t),origin=str(origin(t)),eligible=v is not None,reason=r))
        foldrows.append(dict(fold=fid,train_start=str(train[0][0]),train_end_inclusive=str(train[-1][0]),latest_training_label_release=str(train[-1][0]),earliest_validation_origin=str(origin(start)),validation_start=str(start),validation_end_exclusive=str(end),eligible=len(valid),all_targets=sum(start<=t<end for t,_,_,_ in examples),purge='training t < first validation origin'))
        yt=[y for _,y,_ in train];yv=[y for _,y,_ in valid]
        xtrain,xvalid,means,scales=standardize([v for _,_,v in train],[v for _,_,v in valid])
        candidates=[('seasonal_24',None),('seasonal_168',None),('ols',None)]+[(f'ridge_{a}',a) for a in cfg['ridge_alpha']]+[(f'boost_{p["n_estimators"]}_{p["max_depth"]}',p) for p in cfg['boosting_candidates']]
        for cid,param in candidates:
            try:
                if cid.startswith('seasonal_'):
                    lag=int(cid.split('_')[1]);raw_pred=[history[t-__import__('datetime').timedelta(hours=lag)] for t,_,_ in valid]
                    train_raw=[history[t-__import__('datetime').timedelta(hours=lag)] for t,_,_ in train]
                elif cid=='ols' or cid.startswith('ridge_'):
                    b=linear_fit(xtrain,yt,0 if cid=='ols' else param)
                    raw_pred=linear_predict(xvalid,b);train_raw=linear_predict(xtrain,b)
                else:
                    model=boost_fit(xtrain,yt,param['n_estimators'],param['learning_rate'],param['max_depth'],param['min_samples_leaf'])
                    raw_pred=boost_predict(xvalid,model,param['learning_rate']);train_raw=boost_predict(xtrain,model,param['learning_rate'])
                met=metrics(yv,raw_pred);tr=metrics(yt,train_raw)
                search.append(dict(candidate=cid,fold=fid,params=json.dumps(param),**met,train_mae=tr['mae'],status='ok',failure=''))
                for (t,y,_),p in zip(valid,raw_pred):
                    pred.append(dict(candidate=cid,fold=fid,timestamp=str(t),origin=str(origin(t)),y=y,raw_prediction=p,prediction=max(0,p),residual=y-max(0,p),common=True,status='ok'))
            except Exception as e:
                search.append(dict(candidate=cid,fold=fid,params=json.dumps(param),n=0,mae='',rmse='',bias='',negative_raw='',train_mae='',status='failed',failure=repr(e)))
                raise
    ids=list(dict.fromkeys(r['candidate'] for r in search))
    comparison=[]
    for cid in ids:
        subset=[r for r in pred if r['candidate']==cid]
        if len(subset)!=sum(r['eligible'] for r in foldrows):raise ValueError('candidate mismatch on common mask')
        comparison.append(dict(candidate=cid,scope='common',**metrics([float(r['y']) for r in subset],[float(r['raw_prediction']) for r in subset]),forecast_coverage=1.0))
    winners={family:min((r for r in comparison if r['candidate'].startswith(family)),key=lambda r:(r['mae'],ids.index(r['candidate'])))['candidate'] for family in ('seasonal_','ridge_','boost_')}
    winners['ols']='ols'; selected=[winners['seasonal_'],winners['ols'],winners['ridge_'],winners['boost_']]
    best=min((r for r in comparison if r['candidate'] in selected),key=lambda r:(r['mae'],selected.index(r['candidate'])))['candidate']
    write(out/'fold_manifest.csv',foldrows);write(out/'evaluation_eligibility.csv',elig);write(out/'hyperparameter_search.csv',search);write(out/'development_oof_predictions.csv',[r for r in pred if r['candidate'] in selected]);write(out/'model_comparison.csv',comparison)
    write(out/'fold_metrics.csv',[dict(candidate=r['candidate'],fold=r['fold'],scope='common',n=r['n'],mae=r['mae'],rmse=r['rmse'],bias=r['bias']) for r in search])
    (out/'input_manifest.json').write_text(json.dumps(dict(raw_sha=sha(raw),processed_sha=sha(data),split_sha=sha(split),config_sha=sha(root/config_path),readiness='READY_WITH_LIMITATIONS',time_basis=cfg['time_basis'],development_rows=len(rows),prior_test_exposure='unknown'),indent=2)+'\n')
    # Freeze fitted pipelines using development labels released strictly before the first reserved origin.
    cal_start=datetime.strptime(cfg['development_end_exclusive'],'%Y-%m-%d %H:%M:%S')
    full=[(t,y,v) for t,y,v,r in examples if v is not None and released_train(t,cal_start)]
    final_x,_,mu,scale=standardize([v for _,_,v in full],[])
    final_y=[y for _,y,_ in full]
    models={}
    for family in ('ols','ridge_','boost_'):
        cid=winners[family]
        if family=='ols' or family=='ridge_':
            alpha=0.0 if family=='ols' else float(cid.split('_')[1])
            models[cid]=dict(kind='linear',means=mu,scales=scale,coefficients=linear_fit(final_x,final_y,alpha),alpha=alpha)
        else:
            params=next(p for p in cfg['boosting_candidates'] if cid==f'boost_{p["n_estimators"]}_{p["max_depth"]}')
            intercept,trees=boost_fit(final_x,final_y,params['n_estimators'],params['learning_rate'],params['max_depth'],params['min_samples_leaf'])
            models[cid]=dict(kind='boost',means=mu,scales=scale,intercept=intercept,trees=trees,learning_rate=params['learning_rate'],parameters=params)
    (out/'final_models.json').write_text(json.dumps(models,separators=(',',':'))+'\n')
    (out/'final_model_manifest.json').write_text(json.dumps(dict(selected=winners,primary=best,features=NAMES,postprocessing=cfg['postprocess'],training='development only; last label strictly before first calibration origin',train_rows=len(full),last_train_label=str(full[-1][0]),config_sha=sha(root/config_path),models_sha=sha(out/'final_models.json'),interface='src.predict_baselines.predict_at(t, history, candidate, models)'),indent=2)+'\n')
    print(json.dumps(dict(selected=winners,primary=best,comparison=comparison,folds=foldrows),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/phase3_baselines.json');args=parser.parse_args();run(Path.cwd(),args.config)

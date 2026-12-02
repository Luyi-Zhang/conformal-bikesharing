"""Development-only recipe audit; final models are local trusted run artifacts."""
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime
import joblib
import numpy as np
import sklearn
from src.features import load_development,lookup,features,origin,NAMES
from src.temporal_validation import folds,released_train
from src.quantile_models import fit_quantiles,LEVELS,PARAMS
from src.conformal_metrics import evaluate
from src.conformal import make_cqr_sets

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(root):
    root=Path(root)
    cfg=json.loads((root/"configs/phase3_baselines.json").read_text())
    recipe=json.loads((root/"configs/phase4_quantiles.json").read_text())
    if sha(root/"configs/phase4_quantiles.json")!="fa1f848598acace9886173be091f4198b6745fafd2d6a7f7d4021207dd6e801a":
        raise ValueError("original Phase 4 frozen config fingerprint mismatch")
    selected=recipe["boost_candidates"][3]
    if selected!={k:PARAMS[k] for k in selected} or tuple(recipe["quantiles"])!=LEVELS:
        raise ValueError("selected Phase 4 recipe differs from source implementation")
    data=root/"data/processed/london_cleaned.csv"
    split=root/"results/eda/split_manifest.json"
    if sha(data)!=cfg["data_sha256"] or sha(split)!=cfg["split_sha256"]: raise ValueError("input fingerprint mismatch")
    rows=load_development(data,cfg["development_end_exclusive"])
    history=lookup(rows)
    examples=[(t,y,*features(t,history)) for t,y in rows]
    out=root/"results/quantile_regression"
    out.mkdir(parents=True,exist_ok=True)
    oof=[]
    for fid,start,end in folds(cfg["development_end_exclusive"]):
        train=[(t,y,v) for t,y,v,status in examples if v is not None and released_train(t,start)]
        valid=[(t,y,v) for t,y,v,status in examples if v is not None and start<=t<end]
        models=fit_quantiles(train)
        raw=np.column_stack([m.predict([v for t,y,v in valid]) for m in models])
        corrected=np.maximum(0,np.sort(raw,axis=1))
        for (t,y,v),rr,cc in zip(valid,raw,corrected):
            oof.append(dict(fold=fid,timestamp=str(t),origin=str(origin(t)),y=y,raw_lower=rr[0],raw_median=rr[1],raw_upper=rr[2],
                            lower=cc[0],median=cc[1],upper=cc[2]))
    with (out/"selected_development_oof.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=oof[0]);w.writeheader();w.writerows(oof)
    y=np.array([float(r["y"]) for r in oof]); lo=np.array([float(r["lower"]) for r in oof]); hi=np.array([float(r["upper"]) for r in oof])
    metric=evaluate(y,make_cqr_sets(lo,hi,0,"nonnegative"))
    cal_start=datetime.fromisoformat(cfg["development_end_exclusive"])
    final=[(t,y,v) for t,y,v,status in examples if v is not None and released_train(t,cal_start)]
    models=fit_quantiles(final)
    local=out/"trusted_development_models.joblib"
    joblib.dump(models,local)
    manifest=dict(model_id="boost_200_3_quantile",levels=LEVELS,params=PARAMS,feature_names=NAMES,
                  postprocessing="sort_then_nonnegative_v1",train_rows=len(final),
                  last_train_label=str(final[-1][0]),model_sha=sha(local),
                  raw_sha=sha(root/"data/raw/london_merged.csv"),cleaned_sha=sha(data),
                  split_sha=sha(split),development_oof_n=len(oof),development_metrics=metric,
                  recipe_sha=sha(root/"configs/phase4_quantiles.json"),
                  sklearn_version=sklearn.__version__,notice="Original Phase 4 package recovered; models refitted from original scaled pipeline source.")
    (out/"refit_diagnostic_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print(json.dumps(manifest,indent=2))
    return models,manifest

if __name__=="__main__":run(Path.cwd())

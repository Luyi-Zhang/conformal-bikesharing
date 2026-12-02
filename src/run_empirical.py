"""Retrospective London prequential evaluation with frozen development-only models."""
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
from src.features import lookup,origin
from src.predict_baselines import predict_at
from src.features import features
from src.portable_quantiles import load as load_quantiles,predict as predict_quantiles
from src.calibration_windows import Event,run_stream,issued_set,METHODS
from src.conformal_metrics import evaluate

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,rows,fields=None):
    if fields is None:fields=list(rows[0]) if rows else []
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def run(root):
    root=Path(root)
    protocol=json.loads((root/"configs/research_protocol.json").read_text())
    e_cfg=json.loads((root/"configs/phase7_empirical.json").read_text())
    if e_cfg["alpha"]!=protocol["alpha"] or e_cfg["windows"]!=protocol["windows"] or e_cfg["primary_window"]!=protocol["primary_window"]:
        raise ValueError("empirical configuration differs from protocol")
    qmanifest=json.loads((root/"results/quantile_regression/final_quantile_model_manifest.json").read_text())
    data=root/"data/processed/london_cleaned.csv";split=root/"results/eda/split_manifest.json"
    if sha(data)!=protocol["processed_sha256"] or sha(split)!=protocol["split_sha256"]:
        raise ValueError("data or split fingerprint mismatch")
    quantile_doc,quantile_sha=load_quantiles(root)
    if sha(root/"configs/phase4_quantiles.json")!=qmanifest["config_sha256"]:
        raise ValueError("Phase 4 config checksum mismatch")
    point_models=json.loads((root/"results/baselines/final_models.json").read_text())
    point_manifest=json.loads((root/"results/baselines/final_model_manifest.json").read_text())
    if sha(root/"results/baselines/final_models.json")!=point_manifest["models_sha"]:raise ValueError("point model")
    if qmanifest["last_train_label"]>="2016-03-16 23:00:00" or qmanifest["train_n"]!=9831:
        raise ValueError("quantile train leakage or unexpected sample")
    observed=[]
    with data.open(newline="") as f:
        for r in csv.DictReader(f):observed.append((datetime.fromisoformat(r["timestamp"]),float(r["cnt"])))
    history=lookup(observed)
    eligible_vectors={}
    for t,_ in observed:
        if datetime(2016,3,17)<=t<datetime(2017,1,4):
            vector,status=features(t,history)
            if status=="ok":eligible_vectors[t]=vector
    vector_keys=list(eligible_vectors)
    raw_batch,corrected_batch=predict_quantiles(quantile_doc,np.asarray(list(eligible_vectors.values())))
    quantile_predictions={t:(raw_batch[i],corrected_batch[i]) for i,t in enumerate(vector_keys)}
    cal=[];test=[];elig=[];raw_by_time={}
    for t,y in observed:
        if t<datetime(2016,3,17):continue
        if t>=datetime(2017,1,4):break
        partition="calibration" if t<datetime(2016,8,10) else "test"
        qr_status="ok" if t in quantile_predictions else features(t,history)[1]
        raw,corrected=quantile_predictions.get(t,(None,None))
        point,point_status=predict_at(t,history,point_manifest["primary"],point_models)
        valid=qr_status=="ok" and point_status=="ok"
        elig.append(dict(timestamp=str(t),origin=str(origin(t)),split=partition,eligible=valid,
                         reason="ok" if valid else f"quantile:{qr_status};point:{point_status}"))
        if valid:
            raw_by_time[t]=tuple(map(float,raw))
            e=Event(t,origin(t),t,float(corrected[0]),float(corrected[2]),float(point),float(y))
            (cal if partition=="calibration" else test).append(e)
    if len(cal)<720 or not test:raise ValueError("insufficient calibration or test")
    out=root/"results/empirical";out.mkdir(parents=True,exist_ok=True)
    write(out/"evaluation_eligibility.csv",elig)
    write(out/"calibration_scores.csv",[dict(timestamp=str(e.key),origin=str(e.origin),release=str(e.release),
        cqr_score=max(e.lower-e.y,e.y-e.upper),residual_score=abs(e.y-e.point))
        for e in cal])
    audit=run_stream(cal,test,audit=True)
    preds=[];windows=[]
    for r in audit:
        s=issued_set(r,"nonnegative")
        if s is None:continue
        covered=bool(s.contains(np.array([r["y"]]))[0])
        kind=str(s.kind[0]);lo=float(s.lower[0]);hi=float(s.upper[0])
        width=hi-lo if kind=="finite" else None
        score=(width+20*max(lo-r["y"],0)+20*max(r["y"]-hi,0)) if kind=="finite" else None
        preds.append(dict(timestamp=str(r["key"]),origin=str(r["origin"]),label_release=str(r["release"]),
                          method=r["method"],raw_q05=raw_by_time[r["key"]][0],raw_q50=raw_by_time[r["key"]][1],
                          raw_q95=raw_by_time[r["key"]][2],base_lower=r["lower"],base_upper=r["upper"],point=r["point"],y=r["y"],
                          threshold=r["threshold"],rank=r["rank"],n_scores=r["n"],lower=lo if np.isfinite(lo) else "",
                          upper=hi if np.isfinite(hi) else "",set_kind=kind,covered=int(covered),width=width,
                          interval_score=score,common=True))
        windows.append(dict(timestamp=str(r["key"]),origin=str(r["origin"]),method=r["method"],
                            pool_count=r["n"],rank=r["rank"],threshold=r["threshold"],oldest_score_target=str(r["pool_oldest"]),
                            latest_score_target=str(r["pool_latest"]),pool_digest=r["pool_digest"]))
    write(out/"predictions.csv",preds)
    write(out/"window_audit.csv",windows)
    grouped=defaultdict(list)
    for r in preds:
        dt=datetime.fromisoformat(r["timestamp"])
        for group,value in (("overall","all"),("month",dt.strftime("%Y-%m")),
                            ("hour",f"{dt.hour:02d}"),("weekend",str(dt.weekday()>=5))):
            grouped[(r["method"],group,value)].append(r)
    rows=[]
    for (method,group,value),subset in grouped.items():
        n=len(subset);finite=[r for r in subset if r["set_kind"]=="finite"]
        rows.append(dict(method=method,group=group,value=value,n=n,n_issued=n,n_scored=n,
            n_finite=len(finite),n_empty=sum(r["set_kind"]=="empty" for r in subset),
            n_full=sum(r["set_kind"]=="full" for r in subset),
            coverage=sum(r["covered"] for r in subset)/n,coverage_gap=sum(r["covered"] for r in subset)/n-.9,
            mean_width=sum(r["width"] for r in finite)/len(finite) if finite else "",
            mean_interval_score=sum(r["interval_score"] for r in finite)/len(finite) if finite else "",
            small_group=n<30))
    write(out/"subgroup_metrics.csv",rows)
    write(out/"method_comparison.csv",[r for r in rows if r["group"]=="overall"])
    by_time=defaultdict(dict)
    for r in preds:by_time[r["timestamp"]][r["method"]]=r
    paired=[]
    for key,mapping in by_time.items():
        f=mapping["fixed_cqr"]
        for method,r in mapping.items():
            if method!="fixed_cqr":
                paired.append(dict(timestamp=key,method=method,coverage_diff=r["covered"]-f["covered"],
                            width_diff=r["width"]-f["width"] if r["width"] is not None and f["width"] is not None else "",
                            score_diff=r["interval_score"]-f["interval_score"] if r["interval_score"] is not None and f["interval_score"] is not None else ""))
    write(out/"paired_differences.csv",paired)
    rolling=[]
    for method in METHODS:
        sub=[r for r in preds if r["method"]==method]
        for i in range(167,len(sub)):
            s=sub[i-167:i+1]
            rolling.append(dict(timestamp=sub[i]["timestamp"],method=method,n=168,
                coverage=sum(r["covered"] for r in s)/168,
                width=sum(r["width"] for r in s)/168 if all(r["width"] is not None for r in s) else "",
                actual_span_hours=(datetime.fromisoformat(s[-1]["timestamp"])-datetime.fromisoformat(s[0]["timestamp"])).total_seconds()/3600))
    write(out/"rolling_metrics.csv",rolling)
    # Frozen rule: trailing 168 observations below .85 for >=24 consecutive endpoints.
    episode=[];low=[r for r in rolling if r["method"]=="fixed_cqr"]
    start=None
    for j,r in enumerate(low+[dict(coverage=1.,timestamp="end")]):
        if r["coverage"]<.85:
            if start is None:start=j
        elif start is not None:
            if j-start>=24:episode.append(dict(method="fixed_cqr",start=low[start]["timestamp"],
                                end=low[j-1]["timestamp"],endpoints=j-start))
            start=None
    write(out/"coverage_episodes.csv",episode,["method","start","end","endpoints"])
    manifest=dict(raw_sha=sha(root/"data/raw/london_merged.csv"),cleaned_sha=sha(data),split_sha=sha(split),
                  point_model_sha=sha(root/"results/baselines/final_models.json"),quantile_model_sha=quantile_sha,
                  quantile_source_model_sha256=quantile_doc["source_model_sha256"],
                  protocol_sha=sha(root/"configs/research_protocol.json"),calibration_eligible=len(cal),
                  test_eligible=len(test),predictions=len(preds),method_count=len(METHODS),
                  first_test=str(test[0].key),last_test=str(test[-1].key),
                  first_origin=str(test[0].origin),fixed_pool_n=len([e for e in cal if e.release<=test[0].origin]),
                  readiness="READY_WITH_LIMITATIONS",retrospective=True,
                  actual_release_time_unknown=True,episode_count=len(episode))
    (out/"input_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (out/"validation_report.json").write_text(json.dumps(dict(status="complete",manifest=manifest,
        methods=[r for r in rows if r["group"]=="overall"]),indent=2)+"\n")
    print(json.dumps(manifest,indent=2))
    for r in rows:
        if r["group"]=="overall":print(r["method"],r["coverage"],r["mean_width"],r["mean_interval_score"])

if __name__=="__main__":run(Path.cwd())

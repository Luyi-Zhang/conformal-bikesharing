"""Reproducible paired Monte Carlo study on frozen analytic base forecasts."""
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from src.simulation import generate,STRENGTHS
from src.calibration_windows import run_stream,WINDOWS,METHODS

SEGMENTS={"overall":(0,2880),"pre":(0,720),"transition":(720,1440),"post":(1440,2880)}

def write_csv(path,rows,fields):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader();w.writerows(rows)

def seed_for(seed,scenario_i,strength_i,rep):
    return int(np.random.SeedSequence([seed,scenario_i,strength_i,rep]).generate_state(1)[0])

def run(root, reps=100, seed=6206, smoke=False):
    start=time.monotonic();root=Path(root);out=root/"results"/("simulation_smoke" if smoke else "simulation");out.mkdir(parents=True,exist_ok=True)
    config=json.loads((root/"configs/phase6_simulation.json").read_text())
    if not smoke and (reps!=config["repetitions"] or seed!=config["seed"] or
                      config["windows"]!=list(WINDOWS) or config["alpha"]!=.1 or
                      config["scenario_strengths"]!={k:v for k,v in STRENGTHS.items()}):
        raise ValueError("simulation invocation or source diverges from frozen config")
    allrows=[]; sample=[];adapt=[]
    for si,(scenario,strengths) in enumerate(STRENGTHS.items()):
      for ti,strength in enumerate(strengths):
       for rep in range(reps):
        rs=seed_for(seed,si,ti,rep)
        cal,test,detail=generate(scenario,strength,rs)
        rows=run_stream(cal,test,audit=False)
        by=defaultdict(list)
        for r in rows:
            i=int(r["key"]-test[0].key); method=r["method"]
            if r["status"]!="ok":continue
            q=r["threshold"]; lo=r["point"]-q if method=="fixed_residual" else r["lower"]-q
            hi=r["point"]+q if method=="fixed_residual" else r["upper"]+q
            covered=lo<=r["y"]<=hi
            width=hi-lo
            score=width+20*max(lo-r["y"],0)+20*max(r["y"]-hi,0)
            for segment,(a,b) in SEGMENTS.items():
                if a<=i<b: by[(method,segment)].append((covered,width,score,q,i))
            if rep==0 and scenario in ("unshifted","abrupt_location","combined") and strength in (0.,1.):
                if method in ("fixed_cqr","rolling_cqr_24","rolling_cqr_168") and i%24==0:
                    sample.append(dict(scenario=scenario,strength=strength,replicate=rep,offset=i,method=method,
                                       y=r["y"],lower=lo,upper=hi,threshold=q,covered=int(covered)))
        for (method,segment),items in by.items():
            arr=np.asarray(items,dtype=float)
            allrows.append(dict(scenario=scenario,strength=strength,replicate=rep,seed=rs,method=method,
                                window=int(method.rsplit("_",1)[1]) if method.startswith("rolling_") else "",
                                alpha=.1,segment=segment,n=len(items),coverage=float(arr[:,0].mean()),
                                mean_width=float(arr[:,1].mean()),mean_interval_score=float(arr[:,2].mean()),
                                threshold_sd=float(arr[:,3].std(ddof=1))))
        if scenario=="abrupt_location" and strength==1.:
            for method in ("fixed_cqr","rolling_cqr_24","rolling_cqr_72","rolling_cqr_168","rolling_cqr_336","rolling_cqr_720"):
                seq=by[(method,"overall")]
                cover=np.asarray([v[0] for v in seq],dtype=float)
                trailing=np.convolve(cover,np.ones(168)/168,"valid")
                # At endpoint offset j+167, require 24 consecutive passing
                # windows entirely after the change point.
                hits=[j+167 for j in range(len(trailing)) if j>=720 and trailing[j]>=.87]
                recovered=next((j for j in hits if all(k in hits for k in range(j,j+24))),None)
                adapt.append(dict(scenario=scenario,strength=strength,replicate=rep,method=method,
                                  adaptation_lag=recovered-720 if recovered is not None else "",
                                  censored=recovered is None))
        if smoke:break
       if smoke:break
      if smoke:break
    fields=list(allrows[0]);write_csv(out/"replicate_metrics.csv",allrows,fields)
    write_csv(out/"coverage_trajectories.csv",sample,list(sample[0]) if sample else ["scenario","strength","replicate","offset","method","y","lower","upper","threshold","covered"])
    write_csv(out/"adaptation_summary.csv",adapt,list(adapt[0]) if adapt else ["scenario","strength","replicate","method","adaptation_lag","censored"])
    grouped=defaultdict(list)
    for r in allrows:
        for metric in ("coverage","mean_width","mean_interval_score","threshold_sd"):
            grouped[(r["scenario"],r["strength"],r["method"],r["segment"],metric)].append(r[metric])
    agg=[]
    for key,vals in grouped.items():
        a=np.asarray(vals,dtype=float);n=len(a);sd=float(a.std(ddof=1)) if n>1 else 0.
        half=float(student_t.ppf(.975,n-1)*sd/math.sqrt(n)) if n>1 else None
        agg.append(dict(zip(("scenario","strength","method","segment","metric"),key),
                        repetitions=n,mean=float(a.mean()),sd=sd,mcse=sd/math.sqrt(n),
                        ci95_low=float(a.mean()-half) if half is not None else "",
                        ci95_high=float(a.mean()+half) if half is not None else ""))
    write_csv(out/"aggregate_metrics.csv",agg,list(agg[0]))
    fixed={(r["scenario"],r["strength"],r["replicate"],r["segment"]):r for r in allrows if r["method"]=="fixed_cqr"}
    paired=[]
    for r in allrows:
        f=fixed[(r["scenario"],r["strength"],r["replicate"],r["segment"])]
        if r["method"]!="fixed_cqr":
            paired.append(dict(scenario=r["scenario"],strength=r["strength"],replicate=r["replicate"],
                               method=r["method"],segment=r["segment"],
                               coverage_diff=r["coverage"]-f["coverage"],
                               width_diff=r["mean_width"]-f["mean_width"],
                               score_diff=r["mean_interval_score"]-f["mean_interval_score"]))
    write_csv(out/"paired_differences.csv",paired,list(paired[0]))
    manifest=dict(status="complete",repetitions=reps,seed=seed,scenario_strength_count=sum(map(len,STRENGTHS.values())),
                  replicate_rows=len(allrows),aggregate_rows=len(agg),paired_rows=len(paired),
                  elapsed_seconds=time.monotonic()-start,failures=0,segment_bounds=SEGMENTS,
                  primary_alpha=.1,methods=list(METHODS),synthetic_only=True)
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--reps",type=int,default=100);p.add_argument("--seed",type=int,default=6206);p.add_argument("--smoke",action="store_true")
    args=p.parse_args();run(Path.cwd(),args.reps,args.seed,args.smoke)

"""Independent exchangeable rank validation for signed split CQR."""
import csv
import json
from pathlib import Path
import numpy as np
from src.conformal import cqr_scores,conformal_order_statistic,make_cqr_sets

def run(root):
    out=Path(root)/"results/conformal";out.mkdir(parents=True,exist_ok=True)
    rows=[];summaries=[]
    for n,reps,seed in ((8,5000,5108),(9,5000,5109),(24,5000,5124),(100,5000,5200),(24,50000,6124)):
        rng=np.random.default_rng(seed);hits=[]
        for rep in range(reps):
            y=rng.normal(size=n+1)
            s=cqr_scores(y[:-1],np.full(n,-1.),np.full(n,1.))
            q,k,_=conformal_order_statistic(s,.1)
            pred=make_cqr_sets(np.array([-1.]),np.array([1.]),q)
            hit=bool(pred.contains(np.array([y[-1]]))[0])
            hits.append(hit)
            rows.append(dict(n_calibration=n,replicate=rep,seed=seed,rank=k,threshold=q if np.isfinite(q) else "",
                             set_kind=pred.kind[0],covered=int(hit),nominal=.9))
        estimate=float(np.mean(hits));expected=1. if n==8 else k/(n+1)
        se=float(np.sqrt(estimate*(1-estimate)/reps))
        summaries.append(dict(n_calibration=n,replications=reps,seed=seed,exact_no_tie_rank_coverage=expected,
                              estimate=estimate,mcse=se,ci95_low=max(0.,estimate-1.96*se),
                              ci95_high=min(1.,estimate+1.96*se)))
    with (out/"synthetic_rank_checks.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/"validation_report.json").write_text(json.dumps(dict(status="complete",summaries=summaries,
        notes="One independent calibration and new target per replicate; normal scores continuous; n=8 full-support case."),indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    subset=summaries[:4];ax.errorbar([v["n_calibration"] for v in subset],[v["estimate"] for v in subset],
        yerr=[1.96*v["mcse"] for v in subset],fmt="o",label="Monte Carlo (95% pointwise)")
    ax.plot([v["n_calibration"] for v in subset],[v["exact_no_tie_rank_coverage"] for v in subset],
        "x",label="Exact rank / full support")
    ax.axhline(.9,color="gray",linestyle="--",label="Nominal 90%")
    ax.set(xlabel="Calibration score count",ylabel="Marginal coverage",ylim=(.82,1.02))
    ax.legend();fig.tight_layout()
    (Path(root)/"figures/conformal").mkdir(parents=True,exist_ok=True)
    fig.savefig(Path(root)/"figures/conformal/rank_coverage.svg");plt.close(fig)
    print(json.dumps(summaries,indent=2))
if __name__=="__main__":run(Path.cwd())

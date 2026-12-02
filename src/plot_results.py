"""Generate vector figures from actual recorded simulation and London outputs."""
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(path);plt.close(fig)
def lineplot(path,x,y,groups,xlabel,ylabel,title,nominal=False):
    fig,ax=plt.subplots(figsize=(7,4))
    for label,pts in groups.items():
        pts=sorted(pts)
        ax.plot([a for a,b in pts],[b for a,b in pts],marker="o",label=label)
    if nominal:ax.axhline(.9,color="gray",ls="--",label="Nominal 90%")
    ax.set(xlabel=xlabel,ylabel=ylabel,title=title);ax.legend(fontsize=8)
    save(fig,path)

def simulation(root):
    agg=read(root/"results/simulation/aggregate_metrics.csv")
    sample=read(root/"results/simulation/coverage_trajectories.csv")
    out=root/"figures/simulation";out.mkdir(parents=True,exist_ok=True)
    def subset(scenario="abrupt_location",strength="1.0",segment="post",metric="coverage"):
        return [r for r in agg if r["scenario"]==scenario and r["strength"]==strength and r["segment"]==segment and r["metric"]==metric]
    for no,metric,label in (("02","coverage","Coverage"),("03","mean_width","Mean width (synthetic units)"),("04","mean_interval_score","Mean interval score")):
        groups=defaultdict(list)
        for scenario,strength in (("abrupt_location","1.0"),("variance","1.5"),("covariate","1.0"),("dependence","0.7")):
            for r in subset(scenario,strength,metric=metric):
                if r["method"].startswith("rolling_cqr_"):
                    groups[f"{scenario} {strength}"].append((int(r["method"].split("_")[-1]),float(r["mean"])))
        lineplot(out/f"{no}_{metric}_by_window.svg",None,None,groups,"W eligible scores",label,
                 "Post-change means over 100 independent replicates",nominal=(metric=="coverage"))
    fig,ax=plt.subplots(figsize=(8,4))
    ss=[r for r in sample if r["scenario"]=="abrupt_location" and r["strength"]=="1.0" and r["method"]=="fixed_cqr"]
    ax.plot([int(r["offset"]) for r in ss],[float(r["y"]) for r in ss],lw=.8,label="Synthetic demand, replicate 0")
    ax.axvline(720,color="red",ls="--",label="Shift onset")
    ax.set(xlabel="Test offset",ylabel="Synthetic demand",title="Prespecified abrupt location example")
    ax.legend();save(fig,out/"01_dgp_trajectory.svg")
    fig,ax=plt.subplots(figsize=(6,4))
    for method in ("fixed_cqr","rolling_cqr_24","rolling_cqr_168"):
        s=[r for r in ss if r["method"]==method] if method=="fixed_cqr" else [r for r in sample if r["scenario"]=="abrupt_location" and r["strength"]=="1.0" and r["method"]==method]
        ax.plot([float(r["width"]) if "width" in r else float(r["upper"])-float(r["lower"]) for r in s],
                [float(r["covered"]) for r in s],".",alpha=.3,label=method)
    ax.set(xlabel="Interval width",ylabel="Coverage indicator",title="Prespecified replicate 0")
    ax.legend();save(fig,out/"05_coverage_width_sample.svg")
    for no,field,ylabel in (("06","threshold","CQR threshold"),):
        fig,ax=plt.subplots(figsize=(8,4))
        for method in ("fixed_cqr","rolling_cqr_24","rolling_cqr_168"):
            subset_sample=[r for r in sample if r["scenario"]=="abrupt_location" and r["strength"]=="1.0" and r["method"]==method]
            ax.plot([int(r["offset"]) for r in subset_sample],[float(r[field]) for r in subset_sample],label=method)
        ax.axvline(720,color="gray",ls="--");ax.set(xlabel="Test offset",ylabel=ylabel,title="Abrupt shift, replicate 0")
        ax.legend();save(fig,out/f"{no}_{field}_response.svg")
    trajectory=read(root/"results/simulation/coverage_trajectories_summary.csv")
    fig,ax=plt.subplots(figsize=(8,4))
    for method in ("fixed_cqr","rolling_cqr_24","rolling_cqr_168"):
        s=sorted([r for r in trajectory if r["scenario"]=="abrupt_location" and r["strength"]=="1.0" and r["method"]==method],
                 key=lambda r:int(r["test_offset"]))
        x=np.array([int(r["test_offset"]) for r in s]);m=np.array([float(r["coverage"]) for r in s])
        lower=np.array([float(r["ci95_low"]) for r in s]);upper=np.array([float(r["ci95_high"]) for r in s])
        ax.plot(x,m,label=method);ax.fill_between(x,lower,upper,alpha=.12)
    ax.axvline(720,color="gray",ls="--",label="Change onset");ax.axhline(.9,color="black",ls=":")
    ax.set(xlabel="Test offset",ylabel="Trailing-168 coverage",title="Abrupt shift strength 1; 100 independent replicates")
    ax.legend(fontsize=8);save(fig,out/"07_coverage_trajectory.svg")
    fig,ax=plt.subplots(figsize=(7,4))
    mat=[]
    for strength in (.5,1.,2.):
        row=[]
        for w in (24,72,168,336,720):
            r=next(r for r in subset("abrupt_location",str(strength)) if r["method"]==f"rolling_cqr_{w}")
            row.append(float(r["mean"])-.9)
        mat.append(row)
    im=ax.imshow(mat,cmap="coolwarm",vmin=-.15,vmax=.15,aspect="auto")
    ax.set(xticks=range(5),xticklabels=[24,72,168,336,720],yticks=range(3),yticklabels=[.5,1,2],
           xlabel="W eligible scores",ylabel="Location shift strength",title="Post-change signed coverage gap")
    fig.colorbar(im,ax=ax,label="Coverage minus 0.90");save(fig,out/"08_coverage_gap_heatmap.svg")
    paired=read(root/"results/simulation/paired_differences.csv")
    fig,ax=plt.subplots(figsize=(7,4))
    methods=[f"rolling_cqr_{w}" for w in (24,72,168,336,720)]
    values=[np.mean([float(r["coverage_diff"]) for r in paired if r["scenario"]=="abrupt_location" and r["strength"]=="1.0" and r["segment"]=="post" and r["method"]==m]) for m in methods]
    ax.bar([24,72,168,336,720],values,width=35)
    ax.axhline(0,color="gray");ax.set(xlabel="W eligible scores",ylabel="Coverage difference vs fixed CQR",
        title="Paired post-change difference, 100 replicates")
    save(fig,out/"09_paired_coverage.svg")
    adapt=read(root/"results/simulation/adaptation_summary.csv")
    fig,ax=plt.subplots(figsize=(7,4))
    frac=[np.mean([r["censored"]=="True" for r in adapt if r["method"]==m]) for m in methods]
    ax.bar([24,72,168,336,720],frac,width=35);ax.set(xlabel="W eligible scores",ylabel="Fraction not recovered",
        title="Abrupt shift strength 1, 100 replicates")
    save(fig,out/"10_adaptation_censoring.svg")

def empirical(root):
    out=root/"figures/empirical";out.mkdir(parents=True,exist_ok=True)
    groups=read(root/"results/empirical/subgroup_metrics.csv")
    overall=[r for r in groups if r["group"]=="overall"]
    for no,field,label in (("01","coverage","Coverage"),("02","mean_width","Mean width (rentals)"),
                            ("03","mean_interval_score","Mean interval score")):
        fig,ax=plt.subplots(figsize=(9,4))
        ax.bar([r["method"].replace("rolling_cqr_","W") for r in overall],[float(r[field]) for r in overall])
        if field=="coverage":ax.axhline(.9,color="gray",ls="--",label="Nominal 90%")
        ax.tick_params(axis="x",rotation=40);ax.set(ylabel=label,title=f"London retrospective; n={int(overall[0]['n']):,} common targets")
        save(fig,out/f"{no}_{field}.svg")
    roll=[r for r in overall if r["method"].startswith("rolling_cqr_")]
    lineplot(out/"04_coverage_by_window.svg",None,None,
             {"London":[(int(r["method"].split("_")[-1]),float(r["coverage"])) for r in roll]},
             "W eligible scores","Coverage","Recorded-clock London test, common population",True)
    for no,group,field,xlabel in (("05","month","coverage","Recorded month"),("06","hour","coverage","Recorded hour")):
        data=defaultdict(list)
        for r in groups:
            if r["group"]==group and r["method"] in ("fixed_cqr","rolling_cqr_168"):
                data[r["method"]].append((r["value"],float(r[field])))
        fig,ax=plt.subplots(figsize=(9,4))
        for method,items in data.items():
            items.sort();ax.plot([v for v,m in items],[m for v,m in items],marker=".",label=method)
        ax.axhline(.9,color="gray",ls="--");ax.set(xlabel=xlabel,ylabel="Coverage",title="Retrospective subgroup summary")
        ax.tick_params(axis="x",rotation=40);ax.legend();save(fig,out/f"{no}_{group}_coverage.svg")
    fig,ax=plt.subplots(figsize=(6,4))
    for r in overall:ax.scatter(float(r["mean_width"]),float(r["coverage"]),label=r["method"])
    ax.axhline(.9,color="gray",ls="--");ax.set(xlabel="Mean width (rentals)",ylabel="Coverage",
        title="Common-population coverage-width trade-off")
    ax.legend(fontsize=7);save(fig,out/"07_coverage_width.svg")

if __name__=="__main__":
    root=Path.cwd();simulation(root);empirical(root)

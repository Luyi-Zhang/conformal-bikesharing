"""Pointwise replicate uncertainty for prespecified trailing-168 coverage curves."""
import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
from src.simulation import generate,STRENGTHS
from src.run_simulations import seed_for,write_csv
from src.calibration_windows import run_stream

SELECTED=(("unshifted",0.),("abrupt_location",1.),("combined",1.))
METHODS=("fixed_cqr","rolling_cqr_24","rolling_cqr_168")

def run(root):
    root=Path(root);out=root/"results/simulation"
    by=defaultdict(list)
    for scenario,strength in SELECTED:
        si=list(STRENGTHS).index(scenario);ti=STRENGTHS[scenario].index(strength)
        for rep in range(100):
            cal,test,_=generate(scenario,strength,seed_for(6206,si,ti,rep))
            stream=run_stream(cal,test,audit=False)
            for method in METHODS:
                sub=[r for r in stream if r["method"]==method]
                covered=np.array([(r["lower"]-r["threshold"]<=r["y"]<=r["upper"]+r["threshold"]) for r in sub],dtype=float)
                curve=np.convolve(covered,np.ones(168)/168,"valid")
                for offset in range(167,2880,24):
                    by[(scenario,strength,method,offset)].append(curve[offset-167])
    rows=[]
    for (scenario,strength,method,offset),vals in by.items():
        a=np.asarray(vals);n=len(a);mean=float(a.mean());se=float(a.std(ddof=1)/math.sqrt(n))
        half=float(student_t.ppf(.975,n-1)*se)
        rows.append(dict(scenario=scenario,strength=strength,method=method,test_offset=offset,
                         trailing_eligible=168,repetitions=n,coverage=mean,mcse=se,
                         ci95_low=mean-half,ci95_high=mean+half))
    write_csv(out/"coverage_trajectories_summary.csv",rows,list(rows[0]))
    print(len(rows))
if __name__=="__main__":run(Path.cwd())

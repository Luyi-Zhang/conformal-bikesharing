"""Independent release audit for reproducible counts, links and publication scope."""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))

def run():
    checks={}
    cfg=json.loads((ROOT/"configs/research_protocol.json").read_text())
    for name,key in (("data/raw/london_merged.csv","raw_sha256"),
                     ("data/processed/london_cleaned.csv","processed_sha256"),
                     ("results/eda/split_manifest.json","split_sha256"),
                     ("configs/phase3_baselines.json","phase3_config_sha256")):
        checks[f"sha:{name}"]=sha(ROOT/name)==cfg[key]
    q=json.loads((ROOT/"results/quantile_regression/final_quantile_model_manifest.json").read_text())
    from src.portable_quantiles import load
    doc,portable_sha=load(ROOT)
    checks["phase4_config"]=sha(ROOT/"configs/phase4_quantiles.json")==q["config_sha256"]
    checks["portable_quantile_model"]=portable_sha==json.loads((ROOT/"results/empirical/input_manifest.json").read_text())["quantile_model_sha"]
    e=json.loads((ROOT/"results/empirical/input_manifest.json").read_text())
    s=json.loads((ROOT/"results/simulation/run_manifest.json").read_text())
    checks["population"]=e["calibration_eligible"]==3290 and e["test_eligible"]==3323 and e["predictions"]==9*3323
    checks["source_quantile_models"]=e["quantile_source_model_sha256"]==doc["source_model_sha256"]
    checks["simulation"]=s["replicate_rows"]==61200 and s["failures"]==0 and len(rows(ROOT/"results/simulation/replicate_metrics.csv"))==61200
    checks["rank"]=len(rows(ROOT/"results/conformal/synthetic_rank_checks.csv"))==70000
    checks["trajectory"]=len(rows(ROOT/"results/simulation/coverage_trajectories_summary.csv"))==1026
    comparisons={r["method"]:r for r in rows(ROOT/"results/empirical/method_comparison.csv")}
    report=(ROOT/"report/research_report.md").read_text()
    for method in ("fixed_cqr","rolling_cqr_168"):
        checks[f"report:{method}"]=f"{float(comparisons[method]['coverage']):.2%}" in report
    bad_links=[]
    for name in ("README.md","report/phase5_conformal_report.md","report/phase6_simulation_report.md",
                 "report/phase7_empirical_report.md"):
        p=ROOT/name
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)",p.read_text()):
            if "://" in target or target.startswith("#"):continue
            if not (p.parent/target.split("#")[0]).exists():bad_links.append((name,target))
    checks["markdown_links"]=not bad_links
    pdf=ROOT/"report/research_report.pdf"
    checks["pdf_page_count"]=len(PdfReader(str(pdf)).pages)==6
    tracked=subprocess.check_output(["git","ls-files"],cwd=ROOT,text=True).splitlines()
    forbidden=("results/empirical/predictions.csv","results/empirical/window_audit.csv",
               "results/empirical/calibration_scores.csv","results/quantile_regression/trusted_development_models.joblib")
    checks["local_only_exclusions"]=not any(x in tracked for x in forbidden)
    violations=[]
    for name in tracked:
        if name.startswith(("data/raw/","data/processed/")) and name not in ("data/raw/london_merged.csv","data/processed/london_cleaned.csv"):
            violations.append(name)
    checks["no_new_raw_tables"]=not violations
    result=dict(status="passed" if all(checks.values()) else "failed",
                checks=checks,bad_links=bad_links,violations=violations,
                pdf_pages=len(PdfReader(str(pdf)).pages),tracked_files=len(tracked))
    out=ROOT/"results/integration/release_validation.json"
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
    if result["status"]!="passed":raise SystemExit(1)
if __name__=="__main__":run()

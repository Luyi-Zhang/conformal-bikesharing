"""Build lightweight executable narratives around shared implementation of record."""
import json
from pathlib import Path

def md(s):return dict(cell_type="markdown",metadata={},source=s.splitlines(True))
def code(s):return dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=s.splitlines(True))
def notebook(cells):
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3")),
                nbformat=4,nbformat_minor=5)

BOOKS={
"03_Quantile_Regression.ipynb":[
    md("# Phase 4 — Conditional quantile regression\n\nThe repository reconstructs the documented selected model recipe. See `src/quantile_models.py` and `report/phase4_quantile_report_original.md`; the original serialized model was unavailable on this computer. These cells inspect the development-only fit and do not refit or inspect test outcomes.\n"),
    code("import json\nfrom pathlib import Path\nm=json.loads(Path('results/quantile_regression/reconstruction_manifest.json').read_text())\nassert m['train_rows']==9831 and m['development_oof_n']==1952\nprint(m['params'], m['development_metrics'])\n"),
    md("The base 0.05/0.50/0.95 quantiles are sorted and clipped to nonnegative values before scoring. The prior original report's development width is 543.55; the reconstructed run matches this to two decimals. The original model bytes cannot be compared.\n")],
"04_Conformal_Prediction.ipynb":[
    md("# Phase 5 — Signed CQR, exact rank and inversion\n\nExchangeable calibration and new scores have a symmetric rank conditional on the frozen fit. A chronological time-series test need not have this property. See `report/phase5_math_derivations.md`.\n"),
    code("import numpy as np\nfrom src.conformal import cqr_scores, conformal_order_statistic, make_cqr_sets\ny=np.array([5.,-1.,11.])\ns=cqr_scores(y,np.zeros(3),np.full(3,10.))\nassert s.tolist()==[-5.,1.,1.]\nprint('signed scores',s.tolist())\nprint('n=8',conformal_order_statistic(np.arange(8.),.1))\nprint('n=9',conformal_order_statistic(np.arange(9.),.1))\n"),
    code("import json\nfrom pathlib import Path\nprint(json.loads(Path('results/conformal/validation_report.json').read_text())['summaries'])\n")],
"05_Simulation_Study.ipynb":[
    md("# Phase 6 — Controlled synthetic shifts\n\nAn analytic, fixed base quantile rule is shared across policies. There are 17 scenario/strength combinations with 100 independent replicates. Monte Carlo confidence intervals use the replicate as the independent unit. See `src/simulation.py`.\n"),
    code("import csv, json\nfrom pathlib import Path\nm=json.loads(Path('results/simulation/run_manifest.json').read_text())\nassert m['replicate_rows']==61200 and m['failures']==0\nrows=list(csv.DictReader(Path('results/simulation/aggregate_metrics.csv').open()))\nfor r in rows:\n    if r['scenario']=='abrupt_location' and r['strength']=='1.0' and r['segment']=='post' and r['metric']=='coverage' and r['method'] in ('fixed_cqr','rolling_cqr_168'):\n        print(r['method'],r['mean'],r['ci95_low'],r['ci95_high'])\n")],
"06_Empirical_Study.ipynb":[
    md("# Phase 7 — Retrospective recorded-clock London study\n\nThis notebook reads saved aggregate evaluations. A full model refit and test evaluation require the explicit pipeline flag `--allow-retrospective-test`. The historical source clock and release delay are unresolved.\n"),
    code("import csv, json\nfrom pathlib import Path\nm=json.loads(Path('results/empirical/input_manifest.json').read_text())\nassert m['test_eligible']==3323 and m['predictions']==29907 and m['retrospective']\nfor r in csv.DictReader(Path('results/empirical/method_comparison.csv').open()):\n    print(r['method'],r['coverage'],r['mean_width'],r['mean_interval_score'])\n")],
}

def main(root):
    for name,cells in BOOKS.items():
        (root/"notebooks"/name).write_text(json.dumps(notebook(cells),indent=1,ensure_ascii=False)+"\n")
if __name__=="__main__":main(Path.cwd())

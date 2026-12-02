import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

class AggregateConsistency(unittest.TestCase):
    def test_synthetic_aggregate_from_independent_replicates(self):
        folder=ROOT/"results/simulation"
        manifest=json.loads((folder/"run_manifest.json").read_text())
        self.assertEqual(manifest["failures"],0)
        self.assertEqual(manifest["repetitions"],100)
        self.assertEqual(manifest["replicate_rows"],61200)
        by=defaultdict(list)
        with (folder/"replicate_metrics.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),61200)
        for r in rows:
            key=(r["scenario"],r["strength"],r["method"],r["segment"])
            by[key].append(r)
        with (folder/"aggregate_metrics.csv").open() as f:
            agg=list(csv.DictReader(f))
        self.assertEqual(len(agg),manifest["aggregate_rows"])
        for r in agg:
            key=(r["scenario"],r["strength"],r["method"],r["segment"])
            vals=np.array([float(v[r["metric"]]) for v in by[key]])
            self.assertEqual(len(vals),100)
            self.assertAlmostEqual(vals.mean(),float(r["mean"]),places=11)
            self.assertAlmostEqual(vals.std(ddof=1)/10,float(r["mcse"]),places=11)
    def test_rank_validation_denominator(self):
        folder=ROOT/"results/conformal"
        with (folder/"synthetic_rank_checks.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),70000)
        checks=json.loads((folder/"validation_report.json").read_text())["summaries"]
        for s in checks:
            subset=[r for r in rows if int(r["seed"])==s["seed"]]
            self.assertEqual(len(subset),s["replications"])
            self.assertAlmostEqual(sum(int(r["covered"]) for r in subset)/len(subset),s["estimate"])
        self.assertLessEqual(checks[-1]["ci95_low"],checks[-1]["exact_no_tie_rank_coverage"])
        self.assertGreaterEqual(checks[-1]["ci95_high"],checks[-1]["exact_no_tie_rank_coverage"])

if __name__=="__main__":unittest.main()

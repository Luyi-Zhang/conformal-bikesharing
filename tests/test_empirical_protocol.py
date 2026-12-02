import csv
import hashlib
import json
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class EmpiricalProtocolTests(unittest.TestCase):
    def test_hashes_and_frozen_training(self):
        p=json.loads((ROOT/"configs/research_protocol.json").read_text())
        for file,key in (("data/raw/london_merged.csv","raw_sha256"),
                         ("data/processed/london_cleaned.csv","processed_sha256"),
                         ("results/eda/split_manifest.json","split_sha256")):
            self.assertEqual(hashlib.sha256((ROOT/file).read_bytes()).hexdigest(),p[key])
        q=json.loads((ROOT/"results/quantile_regression/final_quantile_model_manifest.json").read_text())
        self.assertLess(q["last_train_label"],"2016-03-16 23:00:00")
        self.assertEqual(q["train_n"],9831)
    def test_recompute_saved_predictions(self):
        path=ROOT/"results/empirical/predictions.csv"
        if not path.exists():self.skipTest("empirical run not yet completed")
        by={}
        with path.open() as f:
            for r in csv.DictReader(f):
                by.setdefault(r["method"],[]).append(r)
                self.assertEqual(r["origin"]<r["timestamp"],True)
                if r["set_kind"]=="finite":
                    lo=float(r["lower"]);hi=float(r["upper"]);y=float(r["y"])
                    self.assertEqual(int(lo<=y<=hi),int(r["covered"]))
                    self.assertAlmostEqual(hi-lo,float(r["width"]),places=7)
                    self.assertAlmostEqual(hi-lo+20*max(lo-y,0)+20*max(y-hi,0),float(r["interval_score"]),places=7)
        lengths={k:len(v) for k,v in by.items()}
        self.assertEqual(len(set(lengths.values())),1)
        self.assertEqual(set(by),set(json.loads((ROOT/"configs/research_protocol.json").read_text())["methods"]))
        self.assertEqual(len({r["timestamp"] for r in by["fixed_cqr"]}),lengths["fixed_cqr"])
        self.assertEqual(len({r["threshold"] for r in by["fixed_cqr"]}),1)
        for method in by:
            for a,b in zip(by[method],by["raw_qr"]):
                self.assertEqual((a["base_lower"],a["base_upper"]),(b["base_lower"],b["base_upper"]))

if __name__=="__main__":unittest.main()

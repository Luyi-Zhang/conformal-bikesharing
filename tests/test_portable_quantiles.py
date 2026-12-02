"""Golden predictions independently recorded from original Phase 4 joblib files."""
import csv
import unittest
from datetime import datetime
from pathlib import Path
import numpy as np
from src.features import lookup,features
from src.portable_quantiles import load,predict

ROOT=Path(__file__).resolve().parents[1]
GOLDEN={
    "2016-03-17 01:00:00": (64.29600918546048,87.29349097580864,130.89592057289153),
    "2016-08-10 00:00:00": (196.46230276969618,328.0229596635764,569.3107594767285),
    "2016-12-15 12:00:00": (907.3451311209157,1301.378602778404,1366.3440760754236),
}


class OriginalModelPortableTest(unittest.TestCase):
    def test_source_model_predictions_and_fingerprint(self):
        doc,digest=load(ROOT)
        self.assertEqual(digest,"aa4756b15019f0eaa8c10912044d8164b6c67ece676367ff67abe0aab04b77a6")
        with (ROOT/"data/processed/london_cleaned.csv").open(newline="") as f:
            history=lookup([(datetime.fromisoformat(r["timestamp"]),float(r["cnt"])) for r in csv.DictReader(f)])
        for stamp,expected in GOLDEN.items():
            vector,status=features(datetime.fromisoformat(stamp),history)
            self.assertEqual(status,"ok")
            raw,corrected=predict(doc,np.asarray(vector).reshape(1,-1))
            np.testing.assert_allclose(raw[0],expected,atol=1e-9,rtol=0)
            np.testing.assert_allclose(corrected[0],expected,atol=1e-9,rtol=0)

    def test_rejects_nonfinite_features(self):
        doc,_=load(ROOT)
        with self.assertRaises(ValueError):predict(doc,np.full((1,11),np.nan))


if __name__=="__main__":unittest.main()

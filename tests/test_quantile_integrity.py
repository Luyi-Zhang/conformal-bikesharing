import hashlib,json,unittest
from pathlib import Path
import numpy as np
from src.features import load_development,lookup,features,origin,NAMES
from src.temporal_validation import folds,released_train
from src.quantile_metrics import evaluate
from src.run_quantile_regression import preflight

class Integrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path.cwd();cls.cfg=json.loads((cls.root/'configs/phase4_quantiles.json').read_text())
    def test_frozen_hashes_and_partition(self):
        p3,split,h=preflight(self.root,self.cfg)
        self.assertEqual(h['data/processed/london_cleaned.csv'],'9fb35a159e72cb10b8add109dee016063c8b222a953842c7572434624bc691a8')
        self.assertEqual(split['intervals'][0]['end_exclusive'],'2016-03-17 00:00:00')
        self.assertEqual(p3['features'],NAMES)
    def test_existing_three_fold_common_population(self):
        end=self.cfg['folds'][-1]['validation_end_exclusive'];rows=load_development(self.root/'data/processed/london_cleaned.csv',end);hist=lookup(rows)
        self.assertEqual(len(rows),10459)
        found=[]
        for fid,start,stop in folds(end):
            candidates=[t for t,y in rows if start<=t<stop and features(t,hist)[0] is not None]
            self.assertEqual(len(candidates),{'fold_1':672,'fold_2':634,'fold_3':646}[fid])
            self.assertTrue(all(t>=start and origin(t)<t for t in candidates))
            self.assertTrue(all(released_train(t,start) for t,y in rows if t<start-timedelta(hours=1)))
            found.extend(candidates)
        self.assertEqual(len(set(found)),1952)
    def test_reject_wrong_input_or_mask(self):
        bad={**self.cfg,'input_hashes':{**self.cfg['input_hashes'],'data/raw/london_merged.csv':'bad'}}
        self.assertRaises(ValueError,preflight,self.root,bad)
        x={**self.cfg,'folds':[]};self.assertRaises(ValueError,preflight,self.root,x)
from datetime import timedelta
if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from datetime import datetime,timedelta
from src.quantile_metrics import pinball,interval_score,correct_quantiles,crossing_audit,evaluate
from src.quantile_models import fit_triplet,predict_quantiles
from src.features import features,lookup
from src.temporal_validation import folds,released_train

class QuantileCore(unittest.TestCase):
    def test_pinball_and_score(self):
        self.assertAlmostEqual(float(pinball(10,8,.05)),.1)
        self.assertAlmostEqual(float(pinball(8,10,.05)),1.9)
        self.assertEqual(float(pinball(3,3,.5)),0)
        self.assertEqual(float(pinball(10,8,.5)),1.)
        for y in (1.,3.,5.,7.):
            s=float(interval_score(y,2.,6.,.1))
            identity=20*(float(pinball(y,2.,.05))+float(pinball(y,6.,.95)))
            self.assertAlmostEqual(s,identity)
        self.assertRaises(ValueError,interval_score,2.,5.,1.,.1)
        self.assertRaises(ValueError,pinball,0.,1.,0.)
    def test_correction_and_metrics(self):
        raw=np.array([[5.,2.,-1.],[-5.,-2.,-4.],[0.,0.,0.]])
        copy=raw.copy();corr=correct_quantiles(raw,[.05,.5,.95])
        np.testing.assert_array_equal(raw,copy)
        np.testing.assert_array_equal(corr,[[0,2,5],[0,0,0],[0,0,0]])
        self.assertEqual(int(crossing_audit(raw)['crossed'].sum()),2)
        m=evaluate(np.array([0.,1.,2.]),raw)
        self.assertAlmostEqual(m['coverage']+m['lower_miss']+m['upper_miss'],1)
        self.assertRaises(ValueError,correct_quantiles,raw,[.5,.05,.95])
    def test_fit_reproducibility(self):
        X=np.arange(60,dtype=float).reshape(-1,1);y=np.where(X[:,0]<30,1.,10.)
        for fam,p in [('linear',{'l1_alpha':.01}),('boost',{'n_estimators':15,'learning_rate':.2,'max_depth':2,'min_samples_leaf':3})]:
            a,_=fit_triplet(X,y,fam,p);b,_=fit_triplet(X,y,fam,p)
            raw,corr=predict_quantiles(a,X[:8]);np.testing.assert_array_equal(raw,predict_quantiles(b,X[:8])[0]);self.assertEqual(corr.shape,(8,3))
    def test_future_does_not_change_feature(self):
        start=datetime(2020,1,1);t=start+timedelta(hours=170)
        h=lookup([(start+timedelta(hours=i),float(i%24)) for i in range(200)])
        original=features(t,h);h[t]=99999;h[t+timedelta(hours=1)]=99999
        self.assertEqual(original,features(t,h))
        del h[t-timedelta(hours=24)]
        self.assertEqual(features(t,h)[1],'lag_24_missing')
        f=folds('2020-12-31 00:00:00')[0][1]
        self.assertFalse(released_train(f-timedelta(hours=1),f))
if __name__=='__main__':unittest.main()

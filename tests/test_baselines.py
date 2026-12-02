import math
import unittest
from datetime import datetime,timedelta
from src.features import lookup,features,origin
from src.temporal_validation import folds,released_train
from src.baseline_models import standardize,linear_fit,linear_predict,boost_fit,boost_predict,metrics

class Baselines(unittest.TestCase):
    def setUp(self):
        self.start=datetime(2020,1,1)
        self.rows=[(self.start+timedelta(hours=i),float(i%24)) for i in range(200)]
    def test_exact_lags_and_release(self):
        t=self.start+timedelta(hours=168);h=lookup(self.rows)
        v,status=features(t,h)
        self.assertEqual(status,'ok');self.assertEqual(v[0],23);self.assertEqual(v[1],0);self.assertEqual(v[2],0)
        self.assertEqual(origin(t),t-timedelta(hours=1))
        del h[t-timedelta(hours=24)]
        self.assertEqual(features(t,h)[1],'lag_24_missing')
        self.assertRaises(ValueError,lookup,self.rows+[self.rows[0]])
    def test_future_and_reserved_outcomes_do_not_affect_features(self):
        t=self.start+timedelta(hours=168);h=lookup(self.rows)
        original=features(t,h);h[t]=999999;h[t+timedelta(hours=1)]=999999
        self.assertEqual(features(t,h),original)
    def test_folds_and_purge(self):
        f=folds('2020-12-31 00:00:00')
        self.assertEqual(len(f),3);self.assertEqual(f[0][2],f[1][1])
        self.assertFalse(released_train(f[0][1]-timedelta(hours=1),f[0][1]))
        self.assertTrue(released_train(f[0][1]-timedelta(hours=2),f[0][1]))
    def test_training_only_standardization_and_linear_fit(self):
        tr,va,mean,scale=standardize([[0.],[1.],[2.]],[[100000.]])
        self.assertEqual(mean,[1.]);self.assertAlmostEqual(sum(r[1] for r in tr),0)
        x=[[1.,float(i)] for i in range(10)];y=[2+3*i for i in range(10)]
        self.assertTrue(all(abs(a-b)<1e-8 for a,b in zip(y,linear_predict(x,linear_fit(x,y)))))
        self.assertAlmostEqual(sum(a-b for a,b in zip(y,linear_predict(x,linear_fit(x,y,1000)))),0,places=6)
        self.assertLess(abs(linear_fit(x,y,1000)[1]),abs(linear_fit(x,y)[1]))
        self.assertTrue(all(math.isfinite(v) for v in linear_fit([[1.,1.,1.],[1.,2.,2.]], [2.,3.])))
    def test_boost_and_metrics(self):
        x=[[float(i)] for i in range(80)];y=[0. if i<40 else 10. for i in range(80)]
        model=boost_fit(x,y,20,.2,2,5)
        self.assertEqual(boost_predict(x,model,.2),boost_predict(x,boost_fit(x,y,20,.2,2,5),.2))
        self.assertLess(metrics(y,boost_predict(x,model,.2))['mae'],1.)
        m=metrics([0,2],[-1,1]);self.assertEqual(m['mae'],.5);self.assertEqual(m['bias'],.5)
        self.assertRaises(ValueError,metrics,[],[])
if __name__=='__main__':unittest.main()

class FrozenInterface(unittest.TestCase):
    def test_json_pipeline_and_no_future_target_dependence(self):
        from src.predict_baselines import predict_at
        start=datetime(2021,1,1)
        history={start+timedelta(hours=i):float(i%24) for i in range(200)}
        t=start+timedelta(hours=180)
        spec={'ols':dict(kind='linear',means=[0.]*11,scales=[1.]*11,coefficients=[1.]+[0.]*11)}
        a=predict_at(t,history,'ols',spec)
        history[t]=999999;history[t+timedelta(hours=2)]=999999
        self.assertEqual(a,predict_at(t,history,'ols',spec))
        self.assertEqual(a,(1.,'ok'))
        self.assertEqual(predict_at(t,history,'seasonal_168',spec),(12.,'ok'))

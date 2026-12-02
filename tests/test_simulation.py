import unittest
import numpy as np
from src.simulation import generate
from src.run_simulations import seed_for
from src.calibration_windows import run_stream

class SimulationTests(unittest.TestCase):
    def test_seed_and_known_formula(self):
        seed=seed_for(6206,0,0,0)
        c,t,d=generate("unshifted",0.,seed)
        c2,t2,d2=generate("unshifted",0.,seed)
        self.assertEqual(c[0],c2[0])
        self.assertEqual(t[10],t2[10])
        self.assertEqual(len(c),1440)
        self.assertEqual(len(t),2880)
        np.testing.assert_allclose(d["a"],1.)
        np.testing.assert_allclose(d["b"],0.)
        self.assertNotEqual(seed,seed_for(6206,0,0,1))
        self.assertAlmostEqual((t[0].upper-t[0].lower)/(2*d["sigma"][2880]),1.6448536269514722)
    def test_shift_boundary_and_recurrence(self):
        c,t,d=generate("abrupt_location",1.,31)
        self.assertEqual(d["b"][2880+719],0.)
        self.assertEqual(d["b"][2880+720],1.)
        _,_,ar=generate("dependence",.7,31)
        # The DGP is a stationary standardized AR(1), not IID.
        self.assertGreater(np.corrcoef(ar["z"][:-1],ar["z"][1:])[0,1],.65)
    def test_paired_method_keys(self):
        c,t,_=generate("unshifted",0.,7,train_n=20,cal_n=30,test_n=50,change=10)
        rows=run_stream(c,t,windows=(24,),audit=False)
        self.assertEqual(len(rows),50*5)
        self.assertEqual({r["key"] for r in rows if r["method"]=="fixed_cqr"},
                         {r["key"] for r in rows if r["method"]=="rolling_cqr_24"})

if __name__=="__main__":unittest.main()

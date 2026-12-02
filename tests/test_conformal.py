import unittest
import numpy as np
from src.conformal import *
from src.conformal_metrics import evaluate

class ConformalTests(unittest.TestCase):
    def test_signed_score_and_order_statistic(self):
        np.testing.assert_array_equal(cqr_scores(np.array([5.,-1.,11.]),np.array([0.,0.,0.]),np.array([10.,10.,10.])),[-5.,1.,1.])
        self.assertEqual(conformal_order_statistic(np.arange(9.),.1),(8.,9,9))
        self.assertEqual(conformal_order_statistic(np.arange(8.),.1),(float("inf"),9,8))
        self.assertEqual(conformal_order_statistic(np.arange(24.),.1),(22.,23,24))
        self.assertEqual(conformal_order_statistic(np.array([1.,1.,2.]),.5),(1.,2,3))
        self.assertEqual(conformal_order_statistic(np.arange(9.),.1)[1],9)
    def test_bad_inputs(self):
        for fn,args in [(cqr_scores,([1],[2],[1])),(cqr_scores,([np.nan],[0],[1])),(conformal_order_statistic,([], .1)),(conformal_order_statistic,([1], 0))]:
            with self.assertRaises(ValueError): fn(*args)
    def test_inversion_empty_support_and_residual(self):
        s=make_cqr_sets(np.array([0.,0.,0.]),np.array([2.,2.,2.]),-2, "nonnegative")
        self.assertEqual(s.kind.tolist(),["empty"]*3)
        self.assertFalse(s.contains(np.array([0.,1.,2.])).any())
        f=make_cqr_sets(np.array([0.]),np.array([1.]),float("inf"),"nonnegative")
        self.assertEqual(f.kind[0],"full")
        self.assertTrue(f.contains(np.array([0.]))[0])
        a=make_cqr_sets(np.array([1.,1.]),np.array([2.,2.]),0)
        self.assertEqual(a.contains(np.array([1.,2.])).tolist(),[True,True])
        self.assertEqual(evaluate(np.array([1.,2.]),a)["coverage"],1.)
        self.assertEqual(absolute_residual_scores(np.array([1.]),np.array([3.]))[0],2.)
    def test_independent_score_membership(self):
        rng=np.random.default_rng(53)
        lo=rng.normal(size=100); hi=lo+rng.uniform(.1,2,size=100)
        y=rng.normal(size=100)
        for q in (-1.,0.,.5,3.):
            sets=make_cqr_sets(lo,hi,q)
            np.testing.assert_array_equal(sets.contains(y),cqr_scores(y,lo,hi)<=q)

if __name__ == "__main__": unittest.main()

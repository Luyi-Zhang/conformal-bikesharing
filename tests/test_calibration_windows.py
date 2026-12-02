import unittest
from src.calibration_windows import Event,run_stream,issued_set

class WindowTests(unittest.TestCase):
    def events(self,ys):
        return [Event(i,i-1,i,0.,2.,1.,float(y)) for i,y in enumerate(ys)]
    def test_no_current_or_future_leakage(self):
        a=self.events([1.]*10+[10.,20.,30.])
        b=self.events([1.]*10+[999.,888.,777.])
        r1=run_stream(a[:10],a[10:],alpha=.5,windows=(2,))
        r2=run_stream(b[:10],b[10:],alpha=.5,windows=(2,))
        for x,y in zip(r1[:5],r2[:5]):
            self.assertEqual(x["threshold"],y["threshold"])
        fixed=[r["threshold"] for r in r1 if r["method"]=="fixed_cqr"]
        self.assertEqual(len(set(fixed)),1)
        roll=[r["threshold"] for r in r1 if r["method"]=="rolling_cqr_2"]
        self.assertNotEqual(roll[-1],run_stream(a[:10],b[10:],alpha=.5,windows=(2,))[-1]["threshold"])
    def test_delay_and_order(self):
        e=self.events([1.]*10+[10.,1.,1.])
        delayed=e[:10]+[Event(10,9,12,0.,2.,1.,10.),e[11],e[12]]
        r=run_stream(delayed[:10],delayed[10:],alpha=.5,windows=(2,))
        t=[x for x in r if x["method"]=="expanding_cqr"]
        self.assertEqual(t[1]["n"],10)
        self.assertEqual(t[2]["n"],11)
        with self.assertRaises(ValueError):run_stream(e[:10],e[11:]+e[10:11])
    def test_window_membership(self):
        e=self.events([1.]*10+[5.,6.,7.])
        r=run_stream(e[:10],e[10:],alpha=.5,windows=(2,))
        pool=[x for x in r if x["method"]=="rolling_cqr_2"]
        self.assertEqual([x["pool_latest"] for x in pool],[9,10,11])
        self.assertFalse(issued_set(pool[0]).contains(__import__("numpy").array([5.]))[0])

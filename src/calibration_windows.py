"""Causal fixed, expanding and rolling conformal score histories."""
from bisect import bisect_left, insort
from heapq import heappush, heappop
from dataclasses import dataclass
import hashlib
import numpy as np
from src.conformal import conformal_order_statistic

WINDOWS=(24,72,168,336,720)
METHODS=("raw_qr","fixed_residual","fixed_cqr","expanding_cqr") + tuple(f"rolling_cqr_{w}" for w in WINDOWS)

@dataclass(frozen=True)
class Event:
    key: object
    origin: object
    release: object
    lower: float
    upper: float
    point: float
    y: float

class SortedWindow:
    def __init__(self, items):
        self.items=list(items)
        self.sorted=sorted(v for k,v in items)
    def append(self,key,value):
        self.items.append((key,value))
        insort(self.sorted,value)
    def trim(self,n):
        while len(self.items)>n:
            _,v=self.items.pop(0)
            ix=bisect_left(self.sorted,v)
            if ix>=len(self.sorted) or self.sorted[ix]!=v: raise AssertionError("score pool")
            self.sorted.pop(ix)
    def threshold(self,alpha):
        # Exact rank is delegated to the conformal core; an ordered history
        # avoids expensive repeated sorting of overlapping rolling windows.
        n=len(self.sorted)
        if not n: return None,None
        from decimal import Decimal,ROUND_CEILING
        k=int((Decimal(n+1)*(1-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
        return (self.sorted[k-1] if k<=n else float("inf")),k

def run_stream(calibration, test, alpha=.1, windows=WINDOWS, audit=True):
    """Issue before ingesting current label; release<=origin is known before issuance.

    Calibration and test are chronological Event sequences; the caller supplies
    only forecasts independently generated with valid origin-time information.
    Returns one row per method and test event, including full pool membership hash.
    """
    all_events=list(calibration)+list(test)
    if len({e.key for e in all_events})!=len(all_events): raise ValueError("duplicate target")
    if any(a.key>=b.key for a,b in zip(all_events,all_events[1:])): raise ValueError("unordered events")
    if any(e.lower>e.upper or not np.all(np.isfinite([e.lower,e.upper,e.point,e.y])) or e.origin>=e.release for e in all_events):
        raise ValueError("invalid event")
    if not test: raise ValueError("empty test")
    first=test[0].origin
    initial=[e for e in calibration if e.release<=first]
    fixed_cqr=SortedWindow([(e.key,max(e.lower-e.y,e.y-e.upper)) for e in initial])
    fixed_res=SortedWindow([(e.key,abs(e.y-e.point)) for e in initial])
    expanding=SortedWindow(fixed_cqr.items)
    rolling={w:SortedWindow(fixed_cqr.items[-w:]) for w in windows}
    pending=[]
    for e in calibration:
        if e.release>first:heappush(pending,(e.release,e.key,e))
    rows=[]
    methods=("raw_qr","fixed_residual","fixed_cqr","expanding_cqr")+tuple(f"rolling_cqr_{w}" for w in windows)
    for e in test:
        while pending and pending[0][0]<=e.origin:
            _,_,old=heappop(pending)
            val=max(old.lower-old.y,old.y-old.upper)
            expanding.append(old.key,val)
            for w,pool in rolling.items(): pool.append(old.key,val);pool.trim(w)
        for method in methods:
            if method=="raw_qr":pool=None; q=0.; k=None;n=0
            else:
                pool={"fixed_residual":fixed_res,"fixed_cqr":fixed_cqr,"expanding_cqr":expanding}.get(method)
                if pool is None:pool=rolling[int(method.rsplit("_",1)[1])]
                n=len(pool.items)
                if method.startswith("rolling_") and n<int(method.rsplit("_",1)[1]):q=None;k=None
                else:q,k=pool.threshold(alpha)
            oldest=pool.items[0][0] if pool and pool.items else None
            latest=pool.items[-1][0] if pool and pool.items else None
            digest=hashlib.sha256(repr(pool.items).encode()).hexdigest()[:16] if audit and pool else ""
            rows.append(dict(key=e.key,origin=e.origin,release=e.release,method=method,n=n,rank=k,threshold=q,
                             pool_oldest=oldest,pool_latest=latest,pool_digest=digest,
                             lower=e.lower,upper=e.upper,point=e.point,y=e.y,
                             status="ok" if q is not None else "insufficient_history"))
        # Current label enters the history only on a subsequent issuance.
        heappush(pending,(e.release,e.key,e))
    return rows

def issued_set(row,support=None):
    from src.conformal import make_cqr_sets,make_residual_sets
    if row["status"]!="ok": return None
    q=row["threshold"]
    if row["method"]=="fixed_residual":
        return make_residual_sets(np.array([row["point"]]),q,support)
    return make_cqr_sets(np.array([row["lower"]]),np.array([row["upper"]]),q,support)

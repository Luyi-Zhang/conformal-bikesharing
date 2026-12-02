"""Recorded-clock proxy features, never elapsed-hour claims."""
import csv
import math
from datetime import datetime, timedelta

OFFSETS=(1,24,168)

def load_development(path, end):
    with open(path, newline='', encoding='utf-8') as f:
        rows=[(datetime.strptime(r['timestamp'], '%Y-%m-%d %H:%M:%S'), float(r['cnt'])) for r in csv.DictReader(f) if r['timestamp'] < end]
    if not rows or any(a[0]>=b[0] for a,b in zip(rows,rows[1:])):
        raise ValueError('development timestamp keys are not strictly increasing')
    return rows

def lookup(rows):
    out={}
    for t,y in rows:
        if t in out: raise ValueError('ambiguous recorded timestamp')
        out[t]=y
    return out

def origin(t):
    return t-timedelta(hours=1)  # assumed previous completed count released immediately

def features(t, history):
    o=origin(t)
    vals=[]
    for k in OFFSETS:
        ref=t-timedelta(hours=k)
        if ref>o: return None, 'not_released'
        if ref not in history: return None, f'lag_{k}_missing'
        vals.append(history[ref])
    # trailing 24 observed clock labels, complete only; no imputation of demand
    refs=[o-timedelta(hours=j) for j in range(24)]
    if any(q not in history for q in refs): return None,'trailing_24_incomplete'
    vals.append(sum(history[q] for q in refs)/24)
    hour=t.hour; dow=t.weekday(); month=t.month
    vals += [math.sin(2*math.pi*hour/24),math.cos(2*math.pi*hour/24),
             math.sin(2*math.pi*dow/7),math.cos(2*math.pi*dow/7),
             math.sin(2*math.pi*(month-1)/12),math.cos(2*math.pi*(month-1)/12),
             float(dow>=5)]
    return vals, 'ok'

NAMES=['lag_1','lag_24','lag_168','trailing_mean_24','hour_sin','hour_cos','dow_sin','dow_cos','month_sin','month_cos','weekend']

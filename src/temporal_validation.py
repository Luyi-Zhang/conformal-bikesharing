"""Frozen, nonoverlapping chronological development folds."""
from datetime import datetime,timedelta

def folds(end, blocks=3, days=28):
    stop=datetime.strptime(end,'%Y-%m-%d %H:%M:%S')
    return [(f'fold_{i+1}',stop-timedelta(days=days*(blocks-i)),stop-timedelta(days=days*(blocks-i-1))) for i in range(blocks)]

def released_train(t, validation_start):
    return t < validation_start - timedelta(hours=1)

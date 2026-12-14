"""Summarize paired results. Positive deltas favor connectivity reranking."""
import csv
import numpy as np
from cross_fetch import ROOT
from evaluate import save


def paired(left, right):
    diff = right-left
    rng = np.random.default_rng(592)
    samples = rng.choice(diff, size=(2000, len(diff))).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return dict(n=len(diff), ppr=round(left.mean(), 6), connected=round(right.mean(), 6),
                delta=round(diff.mean(), 6), low=round(low, 6), high=round(high, 6),
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))


def report():
    rows = []
    for stage, keys in [('retrieval', ['recall', 'complete', 'any']), ('qa', ['f1', 'em', 'blank']), ('probe', ['hit1', 'hit2', 'hit5'])]:
        for f in sorted(ROOT.glob(f'*-{stage}.csv')):
            name = f.name[:-len(f'-{stage}.csv')]
            with f.open(encoding='utf8') as stream:
                data = list(csv.DictReader(stream))
            if len({r['index'] for r in data}) != len(data):
                raise ValueError('Duplicate rows')
            for metric in keys:
                vals = np.array([[float(r[m+'_'+metric]) for m in ('ppr','connected')] for r in data])
                rows.append(dict(dataset=name, metric=metric, **paired(*vals.T)))
    save(ROOT/'summary.csv', rows)
    times = []
    for f in sorted(ROOT.glob('*-times.csv')):
        ms = np.loadtxt(f,skiprows=1,ndmin=1)
        times.append(dict(dataset=f.name[:-10], n=len(ms), median_ms=round(np.median(ms),4),
                          p95_ms=round(np.percentile(ms,95),4)))
    save(ROOT/'timings.csv',times)


if __name__ == '__main__':
    report()

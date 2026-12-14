"""Validate completed runs, join QA with retrieval, and retain compact comparisons."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from cross_report import paired, report
from cross_fetch import ROOT
from evaluate import save
from sensitivity import DIR, SIZES, WEIGHTS

RESULTS = Path(__file__).parent/'local_results'


def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def key(r):
    return int(r['pool']),float(r['weight'])


def main():
    groups = defaultdict(list)
    grid = rows(DIR/'grid-summary.csv')
    orders = rows(DIR/'order.csv')
    assert len(orders) == len({r['id'] for r in orders}) == 1000
    for r in rows(DIR/'sweep-qa.csv'):
        groups[key(r)].append(r)
    assert set(groups) == {(n,w) for n in SIZES for w in WEIGHTS}
    assert len(grid)==4*len(groups)
    for items in groups.values():
        assert [int(r['index']) for r in items]==list(range(1000))
    for row in grid:
        idx = [i for i, item in enumerate(orders) if row['hops'] in ('all', item['hops'])]
        assert len(idx)==int(row['n'])
        selected = groups[key(row)]
        row['blank'] = sum(int(selected[i]['blank']) for i in idx)
        for metric in ('f1','em'):
            new = np.array([float(selected[i][metric]) for i in idx])
            row[metric] = round(new.mean(),6)
            for ctl in ('ppr','connected'):
                stats = paired(np.array([float(orders[i][ctl+'_'+metric]) for i in idx]),new)
                for k in ('delta','low','high','wins','losses'):
                    row[metric+'_'+ctl+'_'+k] = stats[k]
    save(RESULTS/'sensitivity.csv',grid)
    save(RESULTS/'order-control.csv',rows(DIR/'order-summary.csv'))
    report()
    full = rows(ROOT/'summary.csv')
    f1 = {r['dataset']:int(r['n']) for r in full if r['metric']=='f1'}
    assert len(f1)==7 and sum(f1.values())==5417
    for name,n in f1.items():
        data = rows(ROOT/(name+'-qa.csv'))
        assert sorted(int(r['index']) for r in data)==list(range(n))
    save(RESULTS/'cross-task-full.csv',full)


if __name__ == '__main__':
    main()

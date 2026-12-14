"""Exploratory MuSiQue retrieval grid. The previously reported setting stays fixed."""
from collections import defaultdict
from time import perf_counter_ns
import numpy as np
from connectivity import features, select, walk
from evaluate import read, save, coverage
from local_embed import OUT, DATA, inputs, fingerprint
from cross_report import paired

SIZES = (5, 10, 20, 30, 50, 100)
WEIGHTS = (0, .05, .10, .20, .30, .50, .75)
DIR = OUT / 'sensitivity'


def ranks(docs, queries, links, freq):
    with np.load(OUT / 'bge.npz') as data:
        assert data['signature'].item() == fingerprint(docs + queries)
        vec = data['vectors']
    sim = vec[len(docs):] @ vec[:len(docs)].T
    seeds = np.zeros_like(sim, dtype=np.float64)
    for row, scores in zip(seeds, sim):
        idx = np.argsort(-scores, kind='stable')[:50]
        w = np.exp((scores[idx]-scores[idx[0]])/.10)
        row[idx] = w/w.sum()
    yield from walk(links, freq, seeds)


def main():
    DIR.mkdir(exist_ok=True)
    docs, queries = inputs()
    qs = read(DATA/'musique.json')
    old = read(OUT/'rankings.json')
    assert old['signature'] == fingerprint(docs + queries)
    links, terms, rarity, freq = features(docs)
    results = defaultdict(list)
    for i, scores in enumerate(ranks(docs, queries, links, freq)):
        q = qs[i]
        idx = np.argsort(-scores, kind='stable')[:100].tolist()
        assert idx[:30] == old['candidates'][i]
        gold = {p['title']+'\n'+p['paragraph_text'] for p in q['paragraphs'] if p['is_supporting']}
        for n in SIZES:
            pool = idx[:n]
            available = len(gold.intersection(docs[j] for j in pool))
            for weight in WEIGHTS:
                start = perf_counter_ns()
                chosen = select(queries[i], pool, scores, links, terms, rarity,
                                weights=(weight, .15, .15))
                ms = (perf_counter_ns()-start)/1e6
                if n == 30 and weight == .20:
                    assert chosen == old['methods']['connected'][i]
                if n == 30 and weight == 0:
                    assert chosen == old['no_bridge'][i]
                if n == 5:
                    assert set(chosen) == set(idx[:5])
                r = coverage(q, [docs[j] for j in chosen])
                assert r['hits'] <= available
                results[n,weight].append(dict(index=i, hops=len(gold), pool=n, weight=weight,
                    available=available, recall5=r['recall5'], complete5=r['complete5'],
                    ms=ms, ranks=' '.join(str(idx.index(j)+1) for j in chosen)))
        if (i+1)%100 == 0:
            print(i+1, flush=True)
    assert len(results[30,.20]) == len(qs)
    save(DIR/'grid.csv', (r for rows in results.values() for r in rows))
    summary = []
    for hops in ('all', 2, 3, 4):
        def subset(key):
            return [r for r in results[key] if hops=='all' or r['hops']==hops]
        baseline = subset((5,.20))
        for n, weight in results:
            rows = subset((n,weight))
            ms = [r['ms'] for r in rows]
            row = dict(hops=hops,pool=n,weight=weight,n=len(rows),
                       available_all=sum(r['available']==r['hops'] for r in rows),
                       complete=sum(r['complete5'] for r in rows),
                       median_ms=round(np.median(ms),4),p95_ms=round(np.percentile(ms,95),4))
            for metric in ('recall5','complete5'):
                stats = paired(*(np.array([r[metric] for r in group]) for group in (baseline,rows)))
                row[metric] = stats['connected']
                for k in ('delta','low','high','wins','losses'):
                    row[metric+'_'+k] = stats[k]
            summary.append(row)
    save(DIR/'grid-summary.csv',summary)


if __name__=='__main__':
    main()

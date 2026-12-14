"""QA for every cell of the exploratory grid, sharing identical prompts."""
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from local_embed import inputs, DATA, OUT
from local_qa import ask, payload
from evaluate import read, save, qa_scores
from sensitivity import DIR, ranks, features
from cross_report import paired


def main():
    docs, queries = inputs()
    questions = read(DATA/'musique.json')
    cache = OUT/'answers'
    links, _, _, freq = features(docs)
    top = [np.argsort(-v,kind='stable')[:100].tolist() for v in ranks(docs,queries,links,freq)]
    old = read(OUT/'rankings.json')
    assert [c[:30] for c in top] == old['candidates']
    configs = defaultdict(dict)
    with (DIR/'grid.csv').open() as f:
        for r in csv.DictReader(f):
            i, n, w = int(r['index']), int(r['pool']), float(r['weight'])
            ids = tuple(top[i][int(x)-1] for x in r['ranks'].split())
            configs[i][n,w] = ids
    assert len(configs)==len(queries)
    def one(i):
        q = questions[i]
        refs = [q['answer'], *q['answer_aliases']]
        scores = {}
        rows = []
        assert list(configs[i][30,.2]) == old['methods']['connected'][i]
        for (n,w),ids in configs[i].items():
            if ids not in scores:
                pred = ask(payload(queries[i], [docs[j] for j in ids]), cache)
                em,f1 = qa_scores(pred['answer'],refs) if pred['answer'] else (0,0)
                scores[ids] = dict(em=em,f1=f1,blank=int(not pred['answer']))
            rows.append(dict(index=i,pool=n,weight=w,**scores[ids]))
        return rows
    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for i,rows in enumerate(executor.map(one,range(len(questions))),1):
            for r in rows:
                groups[r['pool'],r['weight']].append(r)
            if i%50 == 0:
                print(i,flush=True)
    save(DIR/'sweep-qa.csv',(r for rows in groups.values() for r in rows))
    with (DIR/'order.csv').open() as f:
        baseline = list(csv.DictReader(f))
    assert [r['id'] for r in baseline] == [q['id'] for q in questions]
    summary = []
    for (n,w),rows in groups.items():
        row = dict(pool=n, weight=w, n=len(rows),blank=sum(r['blank'] for r in rows))
        for key in ('f1','em'):
            v = np.array([r[key] for r in rows])
            if (n,w) == (30,.2):
                assert np.allclose(v,[float(r['connected_'+key]) for r in baseline])
            row[key] = round(v.mean(),6)
            for control in ('ppr','connected'):
                stats = paired(np.array([float(r[control+'_'+key]) for r in baseline]),v)
                for k in ('delta','low','high'):
                    row[key+'_'+control+'_'+k] = stats[k]
        summary.append(row)
    save(DIR/'sweep-qa-summary.csv',summary)


if __name__ == '__main__':
    main()

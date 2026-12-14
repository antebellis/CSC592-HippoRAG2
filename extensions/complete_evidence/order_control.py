"""Keep Extension C's five passages but restore their original PPR order."""
import csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from cross_report import paired
from evaluate import read, save, qa_scores
from local_embed import inputs, OUT, DATA, fingerprint
from local_qa import ask, payload

DIR = OUT / 'sensitivity'


def restore(pool, chosen):
    assert len(chosen) == len(set(chosen)) == 5 and set(chosen) <= set(pool)
    return sorted(chosen, key=pool.index)


def main():
    DIR.mkdir(exist_ok=True)
    docs, queries = inputs()
    questions = read(DATA / 'musique.json')
    rankings = read(OUT / 'rankings.json')
    assert rankings['signature'] == fingerprint(docs + queries)
    methods = rankings['methods']
    previous = {}
    for tag in ('ppr', 'connected'):
        with (OUT / f'qa-1000-{tag}.csv').open() as f:
            previous[tag] = {r['id']: r for r in csv.DictReader(f)}

    def one(i):
        q = questions[i]
        pool = rankings['candidates'][i]
        assert pool[:5] == methods['ppr'][i]
        ids = restore(pool, methods['connected'][i])
        pred = ask(payload(q['question'], [docs[j] for j in ids]), OUT / 'answers')
        em, f1 = qa_scores(pred['answer'], [q['answer'], *q['answer_aliases']]) if pred['answer'] else (0, 0)
        row = dict(id=q['id'], hops=len(q['question_decomposition']), restored_f1=f1,
                   restored_em=em, blank=int(not pred['answer']), prompt_hash=pred['prompt_hash'])
        for tag, data in previous.items():
            old = data[q['id']]
            if ids == methods[tag][i]:
                assert old['prompt_hash'] == pred['prompt_hash'] and float(old['f1']) == f1
            for key in ('em','f1'):
                row[tag+'_'+key] = float(old[key])
            row[tag+'_same'] = int(ids == methods[tag][i])
        return row

    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(one, range(len(questions))):
            rows.append(row)
            if len(rows)%100 == 0:
                save(DIR/'order.csv', rows)
                print(len(rows), flush=True)
    summary = []
    for hops in ('all', 2, 3, 4):
        group = [r for r in rows if hops == 'all' or r['hops'] == hops]
        for left,right in [('ppr','restored'), ('restored','connected'), ('ppr','connected')]:
            for key in ('f1','em'):
                stats = paired(*(np.array([r[tag+'_'+key] for r in group]) for tag in (left,right)))
                stats['before'] = stats.pop('ppr')
                stats['after'] = stats.pop('connected')
                summary.append(dict(hops=hops,metric=key,baseline=left,variant=right,**stats))
    save(DIR/'order-summary.csv', summary)


if __name__ == '__main__':
    main()

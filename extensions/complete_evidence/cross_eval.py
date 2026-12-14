"""Use the same candidate pool, selector and reader on both sides of each pair."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import math
import random
import re
import time
from collections import Counter
import numpy as np
from connectivity import normalize, select, walk, features
from cross_task import inputs, ROOT
from local_embed import OUT, fingerprint, read
from evaluate import save, qa_scores
from local_qa import ask, payload

# Approximate entity mentions without applying the MuSiQue-only extraction cache.
NAME = re.compile(r"\b[A-Z][\w'’-]*(?:[ \t]+(?:(?:de|of|the|and|van|von|da)[ \t]+)?[A-Z][\w'’-]*)*")
STOP = set('the a an he she his her it they this in as after on at by from when who to for'.split())


def proxy(docs):
    links, terms = [], []
    for doc in docs:
        title, body = doc.split('\n', 1)
        names = {normalize(x) for x in NAME.findall(body)}
        names.add(normalize(title))
        links.append({x for x in names if len(x) >= 2 and x not in STOP})
        terms.append(set(normalize(doc).split()))
    freq = Counter(e for group in links for e in group)
    rarity = {e: math.log(len(docs)/n)/math.log(len(docs)) for e, n in freq.items()}
    return links, terms, rarity, freq


def gold(q, name):
    if 'supporting_facts' in q:
        titles = {t for t, _ in q['supporting_facts']}
        join = '' if name == 'hotpotqa' else ' '
        return {t + '\n' + join.join(ss) for t, ss in q['context'] if t in titles}
    return {d['title'] + '\n' + (d['text'] if 'text' in d else d['paragraph_text'])
            for d in q.get('contexts', q.get('paragraphs', [])) if d.get('is_supporting', True)}


def refs(q):
    if 'obj' in q:
        aliases = [q['obj'], q['o_wiki_title']]
        for key in ('possible_answers', 'o_aliases'):
            value = q.get(key, [])
            aliases.extend(json.loads(value) if isinstance(value, str) else value)
        return [s for s in aliases if s]
    value = next(q[key] for key in ('answer', 'reference', 'gold_ans') if key in q)
    return (value if isinstance(value, list) else [value]) + q.get('answer_aliases', [])


def rank(name):
    dataset = name.split('-')[0]
    docs, qs = inputs(dataset)
    queries = [q['question'] for q in qs]
    src = OUT/'bge.npz' if dataset == 'musique' else ROOT/(dataset+'.npz')
    with np.load(src) as data:
        assert data['signature'].item() == fingerprint(docs + queries)
        vec = data['vectors']
    links, terms, rarity, freq = (features if name == 'musique-original' else proxy)(docs)
    sim = vec[len(docs):] @ vec[:len(docs)].T
    top = np.argsort(-sim, kind='stable')[:, :50].copy()
    seeds = np.zeros_like(sim, dtype=np.float64)
    for s, ids, scores in zip(seeds, top, sim):
        v = np.exp((scores[ids]-scores[ids[0]])/.10)
        s[ids] = v/v.sum()
    del sim
    pairs, times, metrics = [], [], []
    universe = set(docs)
    for i, scores in enumerate(walk(links, freq, seeds)):
        ids = np.argsort(-scores, kind='stable')[:30].tolist()
        t = time.perf_counter_ns()
        selected = select(queries[i], ids, scores, links, terms, rarity)
        times.append((time.perf_counter_ns()-t)/1e6)
        pairs.append([ids[:5], selected])
        answers = gold(qs[i], dataset)
        if answers:
            if answers - universe:
                raise ValueError((name, i, 'missing evidence', len(answers - universe)))
            row = {'index': i, 'supports': len(answers)}
            for tag, idx in zip(('bge','ppr','connected'), (top[i,:5], ids[:5], selected)):
                hits = len(answers & {docs[j] for j in idx})
                row[tag+'_recall'] = hits/len(answers)
                row[tag+'_complete'] = int(hits == len(answers))
                row[tag+'_any'] = int(hits > 0)
            metrics.append(row)
    if name == 'musique-original':
        old = read(OUT/'rankings.json')['methods']
        assert pairs == [[a,b] for a,b in zip(old['ppr'],old['connected'])]
    if metrics:
        save(ROOT/(name+'-retrieval.csv'), metrics)
    (ROOT/(name+'-ranks.json')).write_text(json.dumps(pairs))
    print(name,len(pairs),len(metrics),'median,p95',np.percentile(times,[50,95]),flush=True)
    save(ROOT/(name+'-times.csv'), [dict(ms=t) for t in times])


def qa(name, size):
    docs, qs = inputs(name)
    pairs = read(ROOT/(name+'-ranks.json'))
    indices = random.Random(592).sample(range(len(qs)), min(size,len(qs)))
    cache = ROOT/'answers'
    cache.mkdir(exist_ok=True)
    def one(i):
        q = qs[i]
        row = {'index': i}
        predictions = {}
        for tag, ids in zip(('ppr','connected'),pairs[i]):
            key = tuple(ids)
            if key not in predictions:
                predictions[key] = ask(payload(q['question'],[docs[j] for j in ids]),cache)
            pred = predictions[key]
            row[tag+'_em'],row[tag+'_f1'] = qa_scores(pred['answer'],refs(q)) if pred['answer'] else (0,0)
            row[tag+'_blank'] = int(not pred['answer'])
        return row
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(one,indices):
            rows.append(row)
            if len(rows)%25 == 0 or len(rows)==len(indices):
                save(ROOT/(name+'-qa.csv'),rows)
                print(name,len(rows),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names',nargs='+')
    parser.add_argument('--qa',type=int)
    args=parser.parse_args()
    for name in args.names:
        if args.qa:
            qa(name,args.qa)
        else:
            rank(name)

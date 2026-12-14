"""Probe first-hop retrieval on the original local MuSiQue graph."""
import re
import numpy as np
from cross_task import inputs, ROOT
from local_embed import OUT, fingerprint, encode
from evaluate import save
from connectivity import features, walk, select


def single_hop(questions):
    unique = {}
    for q in questions:
        paragraphs = {p['idx']: p for p in q['paragraphs']}
        for step in q['question_decomposition']:
            query = step['question']
            if re.search(r'#\d+', query):
                continue
            doc = paragraphs[step['paragraph_support_idx']]
            text = doc['title']+'\n'+doc['paragraph_text']
            if unique.setdefault(query, text) != text:
                raise ValueError('Ambiguous first step')
    return unique


def main():
    docs, qs = inputs('musique')
    targets = single_hop(qs)
    file = ROOT/'initial.npz'
    if not file.exists():
        encode([], list(targets), file)
    with np.load(OUT/'bge.npz') as stored, np.load(file) as extra:
        assert stored['signature'].item() == fingerprint(docs+[q['question'] for q in qs])
        assert extra['signature'].item() == fingerprint(list(targets))
        sim = extra['vectors'] @ stored['vectors'][:len(docs)].T
    links, terms, rarity, freq = features(docs)
    seeds = np.zeros_like(sim, dtype=np.float64)
    for s, scores in zip(seeds, sim):
        ids = np.argsort(-scores,kind='stable')[:50]
        weights = np.exp((scores[ids]-scores[ids[0]])/.10)
        s[ids] = weights/weights.sum()
    groups = {'single': [], 'single-template': [], 'single-natural': []}
    for i, ((query,target), scores) in enumerate(zip(targets.items(), walk(links, freq, seeds), strict=True)):
        ids = np.argsort(-scores,kind='stable')[:30].tolist()
        selected = select(query, ids, scores, links, terms, rarity)
        row = dict(index=i)
        for name, order in [('ppr',ids[:5]),('connected',selected)]:
            for k in (1,2,5):
                row[f'{name}_hit{k}'] = int(any(docs[j] == target for j in order[:k]))
        groups['single'].append(row)
        groups['single-template' if '>>' in query else 'single-natural'].append(row)
    for name, rows in groups.items():
        save(ROOT/(name+'-probe.csv'), rows)


if __name__ == '__main__':
    main()

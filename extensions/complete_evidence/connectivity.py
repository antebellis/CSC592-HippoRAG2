"""Local BGE, shared-entity PageRank and greedy five-passage selection."""
from collections import Counter
import json
import math
import re
import sys
from evaluate import ROOT, compare, coverage, read, save, summarize
from local_embed import DATA, OUT, fingerprint, inputs

sys.path.insert(0, str(OUT / "deps"))


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def entities(doc):
    values = list(doc["extracted_entities"])
    for triple in doc["extracted_triples"]:
        if len(triple) == 3:
            values.extend((triple[0], triple[2]))
    return {e for v in values if isinstance(v, str) and len(e := normalize(v)) >= 2}


def select(question, candidates, relevance, links, terms, rarity, k=5,
           weights=(0.20, 0.15, 0.15)):
    """Input order breaks ties. No gold answers, hops or support annotations."""
    if len(candidates) != len(set(candidates)) or len(candidates) < k:
        raise ValueError("Invalid candidate pool")
    query = " " + normalize(question) + " "
    query_entities = {e for i in candidates for e in links[i] if f" {e} " in query}
    scale = relevance[candidates[0]] - relevance[candidates[-1]]
    selected, covered = [], set()
    for _ in range(k):
        def gain(i):
            rel = (relevance[i] - relevance[candidates[-1]]) / scale if scale else 0
            bridge = max((rarity[e] for e in links[i] & covered), default=0)
            new = len((links[i] & query_entities) - covered) / max(1, len(query_entities))
            overlap = max((len(terms[i] & terms[j]) / max(1, len(terms[i] | terms[j]))
                           for j in selected), default=0)
            return 0.65 * rel + weights[0] * bridge + weights[1] * new - weights[2] * overlap
        best = max((i for i in candidates if i not in selected), key=gain)
        selected.append(best)
        covered.update(links[best])
    return selected


def walk(links, freq, seeds):
    """Bipartite PPR with passage restarts. Each iteration is two hops."""
    from scipy import sparse
    import numpy as np
    ids = {e: i for i, e in enumerate(sorted(freq)) if freq[e] > 1}
    rows, cols = [], []
    for i, group in enumerate(links):
        for e in sorted(group):
            if e in ids:
                rows.append(i)
                cols.append(ids[e])
    incidence = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(links), len(freq)))
    degree = np.asarray(incidence.sum(axis=1)).ravel()
    entity_degree = np.asarray(incidence.sum(axis=0)).ravel()
    to_entity = (incidence.T @ sparse.diags(1 / np.maximum(1, degree))).tocsr()
    to_passage = (incidence @ sparse.diags(1 / np.maximum(1, entity_degree))).tocsr()
    isolated = degree == 0
    for start in range(0, len(seeds), 32):
        block = seeds[start:start+32].T.copy()
        ranks = block
        for _ in range(10):
            step = to_passage @ (to_entity @ ranks)
            step[isolated] = ranks[isolated]
            ranks = 0.75 * block + 0.25 * step
        yield from ranks.T


def features(passages):
    cache = ROOT / "outputs/musique/openie_results_ner_meta-llama_Llama-3.3-70B-Instruct.json"
    by_passage = {d["passage"]: entities(d) for d in read(cache)["docs"]}
    links = [by_passage[p] for p in passages]
    terms = [set(normalize(p).split()) for p in passages]
    freq = Counter(e for group in links for e in group)
    rarity = {e: math.log(len(links)/n)/math.log(len(links)) for e, n in freq.items()}
    return links, terms, rarity, freq


def main():
    import numpy as np
    passages, queries = inputs()
    questions = read(DATA / "musique.json")
    signature = fingerprint(passages + queries)
    with np.load(OUT / "bge.npz") as data:
        if data["signature"].item() != signature:
            raise ValueError("Embedding order mismatch")
        vectors = data["vectors"]
    links, terms, rarity, freq = features(passages)
    similarity = vectors[len(passages):] @ vectors[:len(passages)].T
    order = np.argsort(-similarity, kind="stable")[:, :50]
    seeds = np.zeros_like(similarity, dtype=np.float64)
    for row, idx, sim in zip(seeds, order, similarity, strict=True):
        weights = np.exp((sim[idx] - sim[idx[0]]) / 0.10)
        row[idx] = weights / weights.sum()
    methods = {"bge": order[:, :5].tolist(), "ppr": [], "connected": []}
    pools = []
    ablations = {"no_bridge": (0, .15, .15), "no_query_coverage": (.20, 0, .15),
                 "no_redundancy_penalty": (.20, .15, 0)}
    controls = {name: [] for name in ablations}
    for question, scores in zip(queries, walk(links, freq, seeds), strict=True):
        candidates = np.argsort(-scores, kind="stable")[:30].tolist()
        pools.append(candidates)
        methods["ppr"].append(candidates[:5])
        methods["connected"].append(select(question, candidates, scores, links, terms, rarity))
        for name, weights in ablations.items():
            controls[name].append(select(question, candidates, scores, links, terms, rarity, weights=weights))
    (OUT / "rankings.json").write_text(json.dumps(dict(signature=signature, methods=methods,
                                                       candidates=pools, no_bridge=controls["no_bridge"])), encoding="utf8")
    results = {}
    for name, ranks in {**methods, **controls}.items():
        rows = [coverage(q, [passages[i] for i in indices])
                for q, indices in zip(questions, ranks, strict=True)]
        results[name] = rows
        save(OUT / f"{name}-retrieval.csv", summarize(rows))
        print(name, next(summarize(rows)), flush=True)
    save(OUT / "ablation.csv", [dict(method=name, **row) for name, rows in results.items()
                                for row in summarize(rows)])
    save(OUT / "retrieval-paired.csv", compare(results["ppr"], results["connected"],
                                               labels=("ppr", "connected")))


if __name__ == "__main__":
    main()

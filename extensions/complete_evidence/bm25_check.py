"""Run a local BM25 control against the saved dense retrieval scores."""
from collections import Counter, defaultdict
import csv
from heapq import nlargest
from math import log1p
import re
from statistics import fmean

from evaluate import HERE, ROOT, compare, coverage, read, save, summarize


def tokens(text):
    return re.findall(r"\w+", text.lower())


def retrieve(questions, passages, k1=1.2, b=0.75):
    queries = [sorted(set(tokens(q["question"]))) for q in questions]
    vocabulary = set().union(*queries)
    postings = defaultdict(list)
    lengths = []
    for i, passage in enumerate(passages):
        words = tokens(passage)
        lengths.append(len(words))
        for term, tf in Counter(words).items():
            if term in vocabulary:
                postings[term].append((i, tf))
    avg = fmean(lengths)
    norm = [k1 * (1 - b + b * length / avg) for length in lengths]
    n = len(passages)
    for query in queries:
        scores = [0.0] * n
        for term in query:
            matches = postings[term]
            df = len(matches)
            idf = log1p((n - df + 0.5) / (df + 0.5))
            for i, tf in matches:
                scores[i] += idf * tf * (k1 + 1) / (tf + norm[i])
        yield [passages[i] for i in nlargest(5, range(n), key=scores.__getitem__)]


def main():
    data = ROOT / "reproduce/dataset"
    questions = read(data / "musique.json")
    passages = [p["title"] + "\n" + p["text"] for p in read(data / "musique_corpus.json")]
    with (HERE / "dense-3102702-questions.csv").open(encoding="utf-8") as f:
        dense = [dict(id=r["id"], hops=int(r["hops"]), recall5=float(r["recall5"]),
                      complete5=int(r["complete5"])) for r in csv.DictReader(f)]
    bm25 = [coverage(q, top) for q, top in zip(questions, retrieve(questions, passages), strict=True)]
    paired = list(compare(bm25, dense, labels=("bm25", "dense")))
    out = ROOT / ".unity/evidence"
    out.mkdir(parents=True, exist_ok=True)
    save(out / "bm25-summary.csv", summarize(bm25))
    save(out / "bm25-vs-dense.csv", paired)
    print(f"{len(passages)} passages, {len(questions)} questions")
    for row in paired:
        print(f"{row['hops']} {row['metric']} BM25={row['bm25']:.2%} dense={row['dense']:.2%}")


if __name__ == "__main__":
    main()

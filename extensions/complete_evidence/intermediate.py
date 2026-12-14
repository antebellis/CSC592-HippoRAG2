"""Question-cluster bootstrap of pooled intermediate-step recall."""
import numpy as np
from evaluate import coverage, read, save, groups
from local_embed import DATA, OUT, inputs


def main():
    docs, _ = inputs()
    questions = read(DATA / "musique.json")
    ranked = read(OUT / "rankings.json")
    methods = dict(ranked["methods"], no_bridge=ranked["no_bridge"])
    rows = {}
    for name, ranks in methods.items():
        rows[name] = [coverage(q, [docs[j] for j in indices])
                      for q, indices in zip(questions, ranks, strict=True)]
    result = []
    for base in ["ppr", "no_bridge"]:
        for (hops, left), (_, right) in zip(groups(rows[base]), groups(rows["connected"]), strict=True):
            total = np.array([r["intermediate_total"] for r in left])
            if not total.sum():
                continue
            x, y = [np.array([r["intermediate_hits"] for r in group]) for group in (left, right)]
            rng = np.random.default_rng(592)
            idx = rng.integers(len(left), size=(2000, len(left)))
            delta = (y-x)[idx].sum(1) / total[idx].sum(1)
            lo, hi = np.quantile(delta, [.025, .975])
            result.append(dict(reference=base, hops=hops, questions=len(left), steps=total.sum(),
                               before=x.sum(), after=y.sum(), difference=round((y-x).sum()/total.sum(), 6),
                               lower95=round(lo, 6), upper95=round(hi, 6)))
    save(OUT / "intermediate.csv", result)


if __name__ == "__main__":
    main()

"""Score MuSiQue evidence coverage from unmodified unity/evaluate.py outputs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from random import Random
import re
from statistics import fmean
import string

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROLES = ("initial", "intermediate", "terminal")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def roles(steps):
    """A reference #N points to the answer of the Nth subquestion (one-based)."""
    parents = [set(map(int, re.findall(r"#(\d+)", s["question"]))) for s in steps]
    if any(any(j < 1 or j >= i for j in refs) for i, refs in enumerate(parents, 1)):
        raise ValueError("Invalid subquestion dependency")
    used = set().union(*parents)
    return ["initial" if not refs else "intermediate" if i in used else "terminal"
            for i, refs in enumerate(parents, 1)]


def coverage(q, top5):
    if len(top5) != 5 or len(set(top5)) != 5:
        raise ValueError(f"{q['id']}: expected five distinct passages")
    gold = {p["idx"]: p["title"] + "\n" + p["paragraph_text"]
            for p in q["paragraphs"] if p["is_supporting"]}
    steps = q["question_decomposition"]
    ids = [s["paragraph_support_idx"] for s in steps]
    if not gold or set(ids) != gold.keys() or len(ids) != len(gold) or len(set(gold.values())) != len(ids):
        raise ValueError(f"{q['id']}: expected one distinct support per step")
    ranks = {p: i for i, p in enumerate(top5, 1)}
    found = [ranks.get(gold[idx], 0) for idx in ids]
    labels = roles(steps)
    n = sum(map(bool, found))
    row = dict(id=q["id"], hops=len(steps), hits=n, recall5=n / len(steps),
               complete5=int(all(found)), ranks=" ".join(map(str, found)), roles=" ".join(labels))
    for role in ROLES:
        row[role + "_hits"] = sum(bool(r) for r, label in zip(found, labels) if label == role)
        row[role + "_total"] = labels.count(role)
    return row


def qa_scores(answer, gold):
    # Same normalization and best-alias scoring as HippoRAG 5c28f92.
    def normalize(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())

    pred = normalize(answer)
    tokens = Counter(pred.split())
    em = f1 = 0
    for alias in gold:
        ref = normalize(alias)
        other = Counter(ref.split())
        overlap = (tokens & other).total()
        em = max(em, int(pred == ref))
        if overlap:
            f1 = max(f1, 2 * overlap / (tokens.total() + other.total()))
    return em, f1


def score(questions, run):
    if run["dataset"] != "musique" or run["stage"] not in {"recall", "dense", "musique"}:
        raise ValueError("Expected a MuSiQue retrieval or QA run")
    if run["questions"] != len(questions) or len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Question count or ID mismatch")
    rows = []
    for q, p in zip(questions, run["predictions"], strict=True):
        gold = {q["answer"], *q["answer_aliases"]}
        if q["question"] != p["question"] or gold != set(p["gold_answers"]):
            raise ValueError(f"{q['id']}: prediction order or gold answers differ")
        row = coverage(q, p["top5"])
        if run["stage"] != "recall":
            row["em"], row["f1"] = qa_scores(p["answer"], gold)
        rows.append(row)
    checks = {"recall5": run["retrieval"]["Recall@5"]}
    if run["stage"] != "recall":
        checks.update(em=run["qa"]["ExactMatch"], f1=run["qa"]["F1"])
    for key, expected in checks.items():
        if abs(fmean(row[key] for row in rows) - expected) > 0.000050001:
            raise ValueError(f"Disagreement with upstream {key}")
    return rows


def groups(rows):
    yield "all", rows
    for hops in sorted({r["hops"] for r in rows}):
        yield hops, [r for r in rows if r["hops"] == hops]


def summarize(rows):
    for hops, group in groups(rows):
        full = sum(r["complete5"] for r in group)
        none = sum(r["hits"] == 0 for r in group)
        summary = dict(hops=hops, questions=len(group), complete=full,
                       partial=len(group)-full-none, missing_all=none,
                       recall5=round(fmean(r["recall5"] for r in group), 6),
                       complete5=round(full/len(group), 6))
        for role in ROLES:
            hits = sum(r[role + "_hits"] for r in group)
            total = sum(r[role + "_total"] for r in group)
            summary.update({role+"_hits": hits, role+"_total": total,
                            role+"_recall": round(hits/total, 6) if total else ""})
        if "f1" in group[0]:
            for label, flag in [("complete", 1), ("incomplete", 0)]:
                subset = [r for r in group if r["complete5"] == flag]
                for key in ("em", "f1"):
                    summary[label+"_"+key] = round(fmean(r[key] for r in subset), 6) if subset else ""
        yield summary


def compare(base, graph, draws=2000, *, labels=("dense", "hipporag")):
    rng = Random(592)
    if [(r["id"], r["hops"]) for r in base] != [(r["id"], r["hops"]) for r in graph]:
        raise ValueError("Unpaired question IDs or hop counts")
    for (hops, left), (_, right) in zip(groups(base), groups(graph), strict=True):
        keys = ["recall5", "complete5"]
        if "f1" in left[0] and "f1" in right[0]:
            keys += ["em", "f1"]
        for key in keys:
            delta = [b[key]-a[key] for a, b in zip(left, right, strict=True)]
            samples = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(draws))
            yield dict(hops=hops, metric=key, questions=len(delta),
                       **{labels[0]: round(fmean(r[key] for r in left), 6),
                          labels[1]: round(fmean(r[key] for r in right), 6)},
                       difference=round(fmean(delta), 6),
                       lower95=round(samples[int(.025*draws)], 6),
                       upper95=round(samples[int(.975*draws)-1], 6))


def save(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path, help="recall-*.json or dense-*.json")
    parser.add_argument("--hipporag", type=Path, help="musique-*.json")
    parser.add_argument("--out", type=Path, default=ROOT / ".unity/evidence")
    args = parser.parse_args()
    questions = read(ROOT / "reproduce/dataset/musique.json")
    runs = {"dense": read(args.dense)}
    if runs["dense"]["stage"] not in {"recall", "dense"}:
        parser.error("First input must be dense retrieval or dense QA")
    if args.hipporag:
        runs["hipporag"] = read(args.hipporag)
        if runs["hipporag"]["stage"] != "musique":
            parser.error("Expected HippoRAG MuSiQue results")
        if runs["dense"]["embedding_revision"] != runs["hipporag"]["embedding_revision"]:
            parser.error("Embedding revisions differ")
    evaluated = {name: score(questions, run) for name, run in runs.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in evaluated.items():
        stem = f"{name}-{runs[name]['job']}"
        save(args.out / f"{stem}-questions.csv", rows)
        summary = list(summarize(rows))
        save(args.out / f"{stem}-summary.csv", summary)
        for s in summary:
            print(f"{stem} hops={s['hops']} Recall@5={s['recall5']:.2%} "
                  f"complete={s['complete']}/{s['questions']} ({s['complete5']:.2%})")
    if args.hipporag:
        save(args.out / f"paired-{runs['dense']['job']}-{runs['hipporag']['job']}.csv",
             compare(evaluated["dense"], evaluated["hipporag"]))


if __name__ == "__main__":
    main()

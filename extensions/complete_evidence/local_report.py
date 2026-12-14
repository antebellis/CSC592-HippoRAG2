"""Audit top-30 eligibility and summarize completed local QA runs without inference."""
import csv
import json
from statistics import fmean
from evaluate import read, save, groups, qa_scores, compare
from local_embed import OUT, DATA, fingerprint, inputs
from local_qa import pilot, MODEL, payload


def audit(questions):
    docs, queries = inputs()
    ranking = read(OUT / "rankings.json")
    if ranking["signature"] != fingerprint(docs + queries):
        raise ValueError("Ranking inputs changed")
    idx = {p: i for i, p in enumerate(docs)}
    results = []
    for i, (q, pool) in enumerate(zip(questions, ranking["candidates"], strict=True)):
        before = ranking["methods"]["ppr"][i]
        after = ranking["methods"]["connected"][i]
        if (len(set(pool)) != 30 or before != pool[:5] or
                len(set(after)) != 5 or not set(after).issubset(pool)):
            raise ValueError(f"Invalid candidates for {q['id']}")
        gold = {idx[p["title"] + "\n" + p["paragraph_text"]] for p in q["paragraphs"] if p["is_supporting"]}
        a, b = gold.issubset(before), gold.issubset(after)
        results.append(dict(hops=len(gold), possible=gold.issubset(pool), gained=b and not a,
                            lost=a and not b, both=a and b, changed=set(before) != set(after)))
    save(OUT / "candidate-audit.csv",
         [dict(hops=h, questions=len(g), **{k: sum(r[k] for r in g) for k in results[0] if k != "hops"})
          for h, g in groups(results)])


def transitions(base, extension):
    changes = {}
    for a, b in zip(base, extension, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Unpaired predictions")
        label = {(0, 0): "neither", (1, 1): "both", (0, 1): "gained", (1, 0): "lost"}
        group = label[a["complete5"], b["complete5"]]
        changes.setdefault(group, []).append(b["f1"] - a["f1"])
    for label, delta in changes.items():
        yield dict(complete_evidence=label, questions=len(delta), f1_difference=round(fmean(delta), 6),
                   higher=sum(x > 0 for x in delta), lower=sum(x < 0 for x in delta),
                   tied=delta.count(0))


def report(questions, indices):
    size = len(indices)
    summaries = []
    arms = {}
    docs, _ = inputs()
    ranks = read(OUT / "rankings.json")["methods"]
    for method in ("nv", "bge", "ppr", "connected"):
        path = OUT / f"qa-{size}-{method}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf8") as f:
            data = list(csv.DictReader(f))
        if [r["id"] for r in data] != [questions[i]["id"] for i in indices]:
            raise ValueError(f"Mismatched QA sample in {path}")
        if method == "nv":
            nv = read(OUT.parent / "results/recall-3102702.json")["predictions"]
        for r, i in zip(data, indices, strict=True):
            q = questions[i]
            context = nv[i]["top5"] if method == "nv" else [docs[j] for j in ranks[method][i]]
            key = fingerprint([json.dumps(payload(q["question"], context), ensure_ascii=False)])
            if r["prompt_hash"] != key:
                raise ValueError("Prompt or ranking changed")
            pred = read(OUT / "answers" / (r["prompt_hash"] + ".json"))
            if pred["model"] != MODEL or pred["prompt_hash"] != key:
                raise ValueError("Unexpected prediction")
            r["empty"] = not pred["answer"]
            r["truncated"] = pred.get("finish") == "length"
            for k in ("f1", "em", "recall5"):
                r[k] = float(r[k])
            r["complete5"] = int(r["complete5"])
            expected = qa_scores(pred["answer"], [q["answer"], *q["answer_aliases"]]) if pred["answer"] else (0, 0)
            if (r["em"], r["f1"]) != expected:
                raise ValueError("QA score mismatch")
        arms[method] = data
        for hops, group in groups(data):
            row = dict(method=method, hops=hops, questions=len(group),
                       unanswered=sum(r["empty"] for r in group), truncated=sum(r["truncated"] for r in group),
                       missing_marker=sum(r["marker"] != "True" for r in group))
            for key in ("recall5", "complete5", "em", "f1"):
                row[key] = round(fmean(float(r[key]) for r in group), 6)
            for label, value in (("complete", 1), ("incomplete", 0)):
                vals = [float(r["f1"]) for r in group if r["complete5"] == value]
                row[label + "_f1"] = round(fmean(vals), 6) if vals else ""
            summaries.append(row)
    if summaries:
        save(OUT / f"qa-{size}-results.csv", summaries)
    if "ppr" in arms and "connected" in arms:
        save(OUT / f"qa-{size}-transitions.csv", transitions(arms["ppr"], arms["connected"]))
    if "bge" in arms and "connected" in arms:
        save(OUT / f"qa-{size}-vs-bge.csv", compare(arms["bge"], arms["connected"],
                                                     labels=("bge", "connected")))


if __name__ == "__main__":
    questions = read(DATA / "musique.json")
    audit(questions)
    report(questions, pilot(questions))
    report(questions, range(len(questions)))

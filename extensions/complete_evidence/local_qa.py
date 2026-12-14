"""Matched local QA on cached top fives. Resumes by hash of the exact request."""
import argparse
from pathlib import Path
import json
import random
import runpy
import time
from os import getpid
from urllib.request import Request, urlopen
from evaluate import ROOT, coverage, qa_scores, read, save, score, summarize, compare
from local_embed import DATA, OUT, fingerprint

MODEL = "llama31-8b-q5km"
URL = "http://127.0.0.1:18592/v1/chat/completions"
TEMPLATE = runpy.run_path(str(ROOT / "src/hipporag/prompts/templates/rag_qa_musique.py"))["prompt_template"]


def pilot(questions):
    rng = random.Random(592)
    selected = []
    for hops, count in [(2, 52), (3, 31), (4, 17)]:
        ids = [i for i, q in enumerate(questions) if len(q["question_decomposition"]) == hops]
        selected += rng.sample(ids, count)
    rng.shuffle(selected)
    return selected


def payload(question, docs):
    text = "".join(f"Wikipedia Title: {p}\n\n" for p in docs) + f"Question: {question}"
    messages = [
        dict(role="system", content="Use the passages to answer the question. Respond only with 'Answer: ' followed by the shortest correct answer. No explanation."),
        dict(role="user", content=TEMPLATE[1]["content"].split("\nThought:")[0]),
        dict(role="assistant", content="Answer: 1862"),
        dict(role="user", content=text),
    ]
    return dict(model=MODEL, messages=messages, temperature=0, seed=592,
                max_tokens=128, stop=["\n"], stream=False)


def ask(body, cache):
    raw = json.dumps(body, ensure_ascii=False)
    key = fingerprint([raw])
    path = cache / (key + ".json")
    if path.exists():
        return read(path)
    start = time.monotonic()
    req = Request(URL, data=raw.encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if result["model"] != MODEL or choice["finish_reason"] not in ("stop", "length"):
        raise ValueError(f"Unexpected response: {result['model']} {choice['finish_reason']}")
    text = choice["message"]["content"]
    answer = text.split("Answer:")[1].strip() if "Answer:" in text else text.strip()
    if choice["finish_reason"] == "length":
        answer = ""
    record = dict(answer=answer, finish=choice["finish_reason"],
                  marker="Answer:" in text, seconds=round(time.monotonic()-start, 3),
                  tokens=result["usage"]["completion_tokens"], model=MODEL, prompt_hash=key)
    tmp = path.with_suffix(f".{getpid()}.tmp")
    tmp.write_text(json.dumps(record), encoding="utf8")
    tmp.replace(path)
    return record


def hipporag_pools(path, questions):
    from connectivity import features, select
    from hipporag_export import digest
    from local_embed import inputs
    passages, _ = inputs()
    lookup = {digest(p): i for i, p in enumerate(passages)}
    links, terms, rarity, _ = features(passages)
    pools = {"hipporag": [], "hipporag_c": []}
    for q, item in zip(questions, read(path), strict=True):
        if q["question"] != item["question"]:
            raise ValueError("Incorrect HippoRAG question order")
        ids = [lookup[key] for key in item["keys"]]
        scores = dict(zip(ids, item["scores"], strict=True))
        if len(ids) != 30 or len(scores) != 30 or item["scores"] != sorted(item["scores"], reverse=True):
            raise ValueError("Expected 30 distinct ranked candidates")
        selected = select(q["question"], ids, scores, links, terms, rarity)
        pools["hipporag"].append([passages[j] for j in ids[:5]])
        pools["hipporag_c"].append([passages[j] for j in selected])
    return pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--methods", nargs="+", default=["bge", "ppr", "connected"],
                        choices=["bge", "ppr", "connected", "nv"])
    source.add_argument("--hipporag", type=Path, help="Unity top-30 export")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--size", type=int, choices=[1, 3, 100, 1000], default=100)
    args = parser.parse_args()
    questions = read(DATA / "musique.json")
    indices = pilot(questions)[:args.size] if args.size <= 100 else list(range(len(questions)))
    pools = {}
    if "nv" in args.methods:
        dense = read(ROOT / ".unity/results/recall-3102702.json")
        score(questions, dense)
        pools["nv"] = [p["top5"] for p in dense["predictions"]]
    if args.hipporag:
        pools = hipporag_pools(args.hipporag, questions)
        args.methods = list(pools)
    elif any(method != "nv" for method in args.methods):
        corpus = read(DATA / "musique_corpus.json")
        passages = [p["title"] + "\n" + p["text"] for p in corpus]
        ranked = read(OUT / "rankings.json")
        if ranked["signature"] != fingerprint(passages + [q["question"] for q in questions]):
            raise ValueError("Ranking inputs changed")
        for name, ranks in ranked["methods"].items():
            pools[name] = [[passages[i] for i in row] for row in ranks]
    cache = OUT / "answers"
    cache.mkdir(exist_ok=True, parents=True)
    stage = "retrieval" if args.retrieval_only else "qa"
    rows = {name: [] for name in args.methods}
    for n, i in enumerate(indices, 1):
        q = questions[i]
        for name, items in rows.items():
            docs = pools[name][i]
            row = coverage(q, docs)
            if args.retrieval_only:
                items.append(row)
                continue
            pred = ask(payload(q["question"], docs), cache)
            row["em"], row["f1"] = (qa_scores(pred["answer"], [q["answer"], *q["answer_aliases"]])
                                    if pred["answer"] else (0, 0))
            row.update({k: pred[k] for k in ("marker", "seconds", "tokens", "prompt_hash")})
            items.append(row)
        if not args.retrieval_only:
            print(n, q["id"], {k: round(v[-1]["f1"], 3) for k, v in rows.items()}, flush=True)
    for name, items in rows.items():
        save(OUT / f"{stage}-{args.size}-{name}.csv", items)
        save(OUT / f"{stage}-{args.size}-{name}-summary.csv", summarize(items))
    pair = ("hipporag", "hipporag_c") if args.hipporag else ("ppr", "connected")
    if all(k in rows for k in pair):
        suffix = "hipporag-paired" if args.hipporag else "paired"
        save(OUT / f"{stage}-{args.size}-{suffix}.csv",
             compare(rows[pair[0]], rows[pair[1]], labels=pair))


if __name__ == "__main__":
    main()

"""Run the pinned authors' methods from the prepared directory."""
import json
import logging
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
from main import get_gold_answers, get_gold_docs, BaseConfig, HippoRAG
from src.hipporag.StandardRAG import StandardRAG

logging.basicConfig(level=logging.INFO)
stage = sys.argv[1]
dataset = "sample" if stage == "sample" else "musique"
dense = stage in ("recall", "dense")
data = Path("reproduce/dataset")
corpus = json.loads((data / f"{dataset}_corpus.json").read_text())
samples = json.loads((data / f"{dataset}.json").read_text())
docs = [d["title"] + "\n" + d["text"] for d in corpus]
queries = [s["question"] for s in samples]
gold = get_gold_docs(samples, dataset)
answers = get_gold_answers(samples)
if dataset == "musique" and (len(queries) != 1000 or not all(gold)):
    raise ValueError("Incomplete evaluation data")

config = BaseConfig(
    save_dir="outputs/" + dataset, dataset=dataset,
    llm_name="meta-llama/Llama-3.3-70B-Instruct", llm_base_url=os.environ["LLM_BASE_URL"],
    embedding_model_name="nvidia/NV-Embed-v2",
    rerank_dspy_file_path="src/hipporag/prompts/dspy_prompts/filter_llama3.3-70B-Instruct.json",
    retrieval_top_k=200, linking_top_k=5, max_qa_steps=3, qa_top_k=5,
    graph_type="facts_and_sim_passage_node_unidirectional", embedding_batch_size=8,
    max_new_tokens=None, corpus_len=len(corpus), openie_mode="online",
    force_index_from_scratch=False, force_openie_from_scratch=False,
)
rag = (StandardRAG if dense else HippoRAG)(global_config=config)
if not dense and dataset == "musique":
    def no_new_extraction(*args, **kwargs):
        raise RuntimeError("Uncached passage in MuSiQue")
    rag.openie.batch_openie = no_new_extraction
if stage != "musique":
    rag.index(docs)
elif not rag.graph.vcount():
    raise RuntimeError("Missing graph. Run index first.")

result = dict(stage=stage, dataset=dataset, questions=len(queries), passages=len(docs),
              embedding_revision=rag.embedding_model.embedding_model.config._commit_hash,
              job=os.getenv("SLURM_JOB_ID"))
if stage == "index":
    result["graph"] = rag.get_graph_info()
    if not rag.graph.vcount() or not rag.graph.ecount():
        raise RuntimeError("Empty graph")
else:
    if stage == "recall":
        rows, metrics = rag.retrieve(queries=queries, gold_docs=gold)
    else:
        rows, _, _, metrics, qa = rag.rag_qa(queries=queries, gold_docs=gold, gold_answers=answers)
        result["qa"] = qa
        if not any(r.answer for r in rows):
            raise RuntimeError("No QA responses")
    result["retrieval"] = metrics
    if len(rows) != len(queries) or not all(r.docs for r in rows):
        raise RuntimeError("Incomplete retrieval")
    result["predictions"] = [
        dict(question=q, top5=r.docs[:5], answer=getattr(r,"answer",None), gold_answers=sorted(a))
        for q, r, a in zip(queries, rows, answers)
    ]
out = Path("results")
out.mkdir(exist_ok=True)
(out / f"{stage}-{result['job']}.json").write_text(json.dumps(result, indent=2, default=str))
result.pop("predictions", None)
print("RESULT", json.dumps(result, default=str))

# Complete evidence retrieval on MuSiQue

How often do the five retrieved passages include **every annotated supporting passage**? This measures evidence availability. A reader may use different evidence or answer from memory.

## Run

From the repository root with Python 3.10 or newer. No model, GPU or extra packages required.

```bash
python extensions/complete_evidence/evaluate.py .unity/results/recall-3102702.json
python -m unittest discover -s extensions/complete_evidence
```

On Unity, use the original runner's JSON files. Replace JOB with the completed QA job ID.

```bash
r=.unity/current/results
python extensions/complete_evidence/evaluate.py "$r/dense-JOB.json" --hipporag "$r/musique-JOB.json"
```

The first command uses the locally saved baseline. Raw predictions stay outside Git. The derived dense CSVs in this folder come from job 3102702. New outputs go to `.unity/evidence/` or `--out DIR`.

For a CPU-only check from a fresh clone, run `python extensions/complete_evidence/bm25_check.py`. It compares BM25 with the saved dense scores on all 1,000 questions. The control CSV reports dense minus BM25. BM25 uses lowercase word tokens, unique query terms, k1=1.2, b=0.75 and corpus order for ties.

## Read the results

- Recall@5 averages each question's fraction of annotated passages retrieved. Complete Recall@5 averages the indicator that all were found. Columns use fractions from 0 to 1.
- Per-question ranks follow decomposition order. Zero means absent from the top five. An initial step has no dependencies, an intermediate step consumes and supplies an answer, and a terminal step supplies no later step. Role recall pools steps. Blank cells have no observations.
- QA runs include exact match and token F1 by evidence completeness and hop count. These associations are descriptive. Only two dense four-hop cases have complete evidence.
- Paired comparisons subtract dense from HippoRAG per question. The 95% percentile intervals use 2,000 paired bootstrap draws with seed 592. The question is the sampling unit.
- Preserve original row order. The runner saves question text and answer aliases without IDs. Both are checked before assigning dataset IDs. Two records have identical text and answers, so swapping just those rows cannot be detected.

## Two-GPU retry for Unity job 3113961

From the local repo root, use `python extensions/complete_evidence/unity_job.py --preview` to inspect the request. This targets the existing Unity checkout at bf8b236 with a completed graph, passage embeddings and model caches.

`python extensions/complete_evidence/unity_job.py --replace-pending 3113961` submits the smaller job on hold, holds the original pending job (may reset priority), then releases the new one. Keep the original held to avoid simultaneous writes. If interrupted, check both with `ssh unity 'squeue -u $USER'` before releasing either one.

The first GPU encodes passage and fact queries in batches of eight, then exits. Llama uses both GPUs. The CPU retrieval process reads the saved vectors. This skips the sample and reuses the existing MuSiQue index.

After completion, run `python extensions/complete_evidence/unity_job.py --collect JOB` with the numeric QA job ID. It downloads both JSON files and scores them locally.

If workspace SSH is blocked, run `python extensions/complete_evidence/watch_unity.py` in a regular terminal with working noninteractive Unity SSH. It tracks the newest project QA job submitted in the past seven days, writes local `.unity/queue.txt` every two minutes and downloads both results on completion. Use `--job JOB` to select a job, `--once` for one check or Ctrl+C to stop. No scheduler changes.

# Evidence coverage and passage selection

I used Complete@5 to check whether the reader received every annotated supporting passage. The reranker selects five of the top 30 PageRank candidates using relevance, shared entities, query coverage and word overlap.

- [Local setup and QA](LOCAL.md)
- [Final results and controls](local_results/SENSITIVITY.md)
- [Original MuSiQue comparison](local_results/RESULTS.md)

## Score saved Unity predictions

Run from the repository root. The raw JSON files are local to the Unity run. A fresh clone includes the summary CSVs. Replace JOB with your job ID.

```bash
r=.unity/current/results
python extensions/complete_evidence/evaluate.py "$r/recall-JOB.json"
python extensions/complete_evidence/evaluate.py "$r/dense-JOB.json" --hipporag "$r/musique-JOB.json"
```

Use the first command after retrieval and the second after QA. Preserve row order so the evaluator can match questions to the original dataset. Results go to `.unity/evidence/`. CSV scores use fractions, and zero in a passage rank means the passage was missing.

## Optional two-GPU run

The retry scripts assume an existing index, model cache and SSH host named `unity`. Run `python extensions/complete_evidence/unity_job.py --preview` to inspect the request. The retry encodes queries first, freeing both GPUs for Llama. Avoid concurrent writes to the same index.

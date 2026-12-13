# CSC592 · HippoRAG 2 on Unity

Use a full clone in your own directory under `/work/pi_…` on Unity.

```bash
git clone https://github.com/antebellis/CSC592-HippoRAG2.git
cd CSC592-HippoRAG2
bash unity/start.sh full
squeue -u "$USER"
```

Omit `full` to run setup and the CUDA test only. From Windows, `python unity/deploy.py` sends committed main via SSH and starts that same test.

The full run installs separate embedding and vLLM environments. A successful CUDA test releases dense retrieval and graph indexing. After indexing and server setup, a single node runs Llama 3.3 70B Instruct on two 80 GB GPUs and NV-Embed-v2 on a third. It checks the sample before evaluating dense and HippoRAG 2. The model comes from Unity’s shared Llama snapshot. No external chat API key is required.

Check `hippo-*.log` for `CUDA embedding OK` and `benchmark-*.log` for `RESULT`. Metrics and top-five passages per question are under `.unity/current/results/`. Package versions are under `.unity/`.

| MuSiQue target (%) | Recall@5 | QA F1 |
|---|---:|---:|
| Dense | 69.7 | 45.7 |
| HippoRAG 2 | 74.7 | 48.6 |

Source: arXiv:2502.14802v2, Tables 2–3. The runner extracts `5c28f92`, the last main revision before v2. It reuses all 11,656 Llama extractions for 1,000 questions. Current upstream rejects that cache. The prepared copy replaces a debugger with the missing dense QA prompt manager, defers unused imports, uses literal parsing and limits loader workers. Both methods share passage embeddings with batch size 8. Top-5 triples and passages, synonym threshold 0.8, PPR damping 0.5 and temperature 0 match the paper.

QA sends up to four requests concurrently, preserves question order and allows 20 minutes per read. The SQLite cache reuses finished answers on restart.

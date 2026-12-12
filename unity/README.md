# CSC592 · HippoRAG 2 on Unity

From the Windows repo root, run `python unity/deploy.py`. It sends committed `main` over SSH as a Git bundle, clones under your Unity work group and submits setup plus a CUDA smoke test. If you have multiple groups, append the chosen `pi_…` name. Existing runs are preserved.

Alternatively, after pushing to GitHub, run on Unity from your personal directory under `/work/pi_…`:

```bash
git clone https://github.com/antebellis/CSC592-HippoRAG2.git
cd CSC592-HippoRAG2
bash unity/start.sh
```

Use a full clone. Check `squeue -u "$USER"`, then `setup-*.log` and `hippo-*.log` for `CUDA embedding OK`. Setup saves package versions and commit IDs in `.unity/`. Smoke loads NV-Embed-v2 with its model code. It does not call a chat API.

## Evaluation

Use an approved OpenAI-compatible endpoint serving `meta-llama/Llama-3.3-70B-Instruct`. Set `LLM_BASE_URL` (including `/v1`) and `HIPPO_API_KEY` in the submitting shell. Use a placeholder for a keyless server. Run from the clone, one job at a time.

```bash
sbatch unity/run.sbatch sample
sbatch --time=08:00:00 unity/run.sbatch dense
sbatch --time=08:00:00 unity/run.sbatch musique
```

Read Recall@5 and QA F1 in the Slurm logs. MuSiQue targets in arXiv:2502.14802v2, Tables 2–3, are 69.7 / 45.7 for dense and 74.7 / 48.6 for HippoRAG 2 (percent). The sample is only a pipeline check.

The runner extracts `5c28f92`, the last main revision before v2. Current upstream rejects the included Llama OpenIE cache. The prepared copy defers unused backend imports, uses literal parsing and reduces loader workers. It preserves NV-Embed-v2, top-5 triples and passages, synonym threshold 0.8, damping 0.5 and temperature 0. MuSiQue reuses all 11,656 extractions for 1,000 questions.

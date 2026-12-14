# Running HippoRAG 2 on Unity

Use a full clone in your Unity work directory. The scripts use Slurm, Conda and Python 3.11. They install the [embedding packages](requirements.txt) and [vLLM packages](server-setup.sbatch) in separate environments. You need access to Unity’s shared Llama 3.3 70B Instruct weights for QA.

```bash
git clone https://github.com/antebellis/CSC592-HippoRAG2.git
cd CSC592-HippoRAG2
bash unity/start.sh full
squeue -u "$USER"
```

Omit `full` for setup and a CUDA test only. The full workflow runs the test, dense retrieval and indexing before QA. Look for `CUDA embedding OK` in `hippo-*.log` and `RESULT` in `benchmark-*.log`. Predictions go to `.unity/current/results/`. The setup jobs save package versions under `.unity/`.

## What came up during reproduction

- **Git history matters.** The current upstream loader rejected the supplied MuSiQue extractions. [prepare.py](prepare.py) extracts the paper-era source from `5c28f92` into a separate directory and checks all 11,656 passages. For a shallow clone, run `git fetch --unshallow`.
- **Use the setup script.** It removes a debugger stop, initializes the missing dense QA prompt manager and reduces data loader workers. The server and embedding scripts pin different Transformers versions.
- **Check the model path.** [benchmark.sbatch](benchmark.sbatch) points to a specific Unity snapshot. Check that it is readable before submitting. The reader runs locally on the compute node.
- **GPU allocation was the bottleneck.** Indexing needs one GPU. QA requests three 80 GB GPUs on one node. Dense retrieval and indexing finished, but the full QA comparison did not. A pending job in `squeue` can simply mean the node is unavailable.

The paper reports 69.7% dense Recall@5 on 1,000 MuSiQue questions. I got 69.38%. See [Tables 2 and 3](https://arxiv.org/pdf/2502.14802v2#page=7) for the published results.

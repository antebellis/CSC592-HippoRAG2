# CSC 592 final project: HippoRAG 2

I tested whether a retriever gives a language model **all** the passages it needs to answer a multi-hop question. On 1,000 MuSiQue questions, my Unity run matched the paper’s dense retrieval result within 0.32 percentage points (69.38% vs. 69.7% Recall@5). Only 375 questions had all their supporting passages in the top five.

I then tested a different way to pick five passages from the top 30. On a smaller local graph, favoring passages that share uncommon entities raised complete evidence coverage from 18.2% to 25.0% and answer F1 from 25.76% to 29.55%. The full HippoRAG 2 run with Llama 3.3 70B did not finish.

[Paper](https://arxiv.org/abs/2502.14802v2) · [Original HippoRAG code](https://github.com/OSU-NLP-Group/HippoRAG) · [Results and controls](https://github.com/antebellis/CSC592-HippoRAG2/blob/extension/local-experiments/extensions/complete_evidence/local_results/SENSITIVITY.md)

## Quick check on a CPU

This compares BM25 with the saved dense retrieval scores. It uses Python 3.13 and the standard library. No model download or GPU is needed.

```bash
git clone -b extension/local-experiments https://github.com/antebellis/CSC592-HippoRAG2.git
cd CSC592-HippoRAG2
python extensions/complete_evidence/bm25_check.py
```

Expect 44.32% Recall@5 for BM25 and 69.38% for dense retrieval. The script writes CSVs to `.unity/evidence/`.

## Run the experiments

| Goal | Setup | Instructions |
|---|---|---|
| Local retrieval and QA | Windows 11, Python 3.13, NumPy, SciPy, ONNX Runtime and Tokenizers. QA uses llama.cpp and an NVIDIA GPU. | [Local setup and pinned packages](https://github.com/antebellis/CSC592-HippoRAG2/blob/extension/local-experiments/extensions/complete_evidence/LOCAL.md) |
| Paper reproduction | Unity, Slurm, Conda and Python 3.11. The scripts install PyTorch and vLLM in separate environments. | [Unity setup](unity/README.md) |

The `main` branch contains the reproduction. The [experiment branch](https://github.com/antebellis/CSC592-HippoRAG2/tree/extension/local-experiments/extensions/complete_evidence) adds the reranker, evaluation scripts and results. Use a full clone for Unity. Its setup reads an older commit to match the authors’ cached extractions.

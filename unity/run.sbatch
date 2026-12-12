#!/bin/bash -l
#SBATCH --job-name=hippo
#SBATCH --partition=gpu-highvram,gpu-preempt-highvram
#SBATCH --gpus=1
#SBATCH --constraint=a100|h100|l40s|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=hippo-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
module load conda/latest
base="$PWD/.unity"
conda activate "$base/env"
export HF_HOME="$base/hf" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd -P "$base/current"
echo "Source directory $PWD"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
model=meta-llama/Llama-3.3-70B-Instruct
mode=${1:-smoke}
case "$mode" in
    smoke)
        export HF_HUB_OFFLINE=1
        python - <<'PY'
import torch
from src.hipporag.embedding_model.NVEmbedV2 import NVEmbedV2EmbeddingModel
from src.hipporag.utils.config_utils import BaseConfig
import numpy as np
if not torch.cuda.is_available():
    raise RuntimeError("No CUDA device")
encoder = NVEmbedV2EmbeddingModel(BaseConfig(embedding_model_name="nvidia/NV-Embed-v2"))
vec = encoder.batch_encode(["Where is Rhode Island?"])
if vec.shape != (1, 4096) or not np.isfinite(vec).all() or not torch.cuda.memory_allocated():
    raise RuntimeError("NV-Embed-v2 smoke test failed")
print("CUDA embedding OK", vec.shape, encoder.embedding_model.config._commit_hash)
PY
        exit 0 ;;
    sample|musique) entry=main.py; dataset=$mode; prefix=outputs ;;
    dense) entry=main_dpr.py; dataset=musique; prefix=outputs/dense ;;
    *) echo "Choose smoke, sample, dense or musique" >&2; exit 2 ;;
esac
: "${LLM_BASE_URL:?Set the Llama endpoint including /v1}"
: "${HIPPO_API_KEY:?Set the endpoint key or a placeholder for a keyless local server}"
export OPENAI_API_KEY="$HIPPO_API_KEY"
python - "$LLM_BASE_URL" "$model" <<'PY'
import sys
from openai import OpenAI
client = OpenAI(base_url=sys.argv[1], timeout=15, max_retries=1)
if sys.argv[2] not in {m.id for m in client.models.list().data}:
    raise SystemExit("Llama-3.3-70B-Instruct not served at this endpoint")
PY
python "$entry" --dataset "$dataset" --save_dir "$prefix" --llm_name "$model" \
    --llm_base_url "$LLM_BASE_URL" --embedding_name nvidia/NV-Embed-v2

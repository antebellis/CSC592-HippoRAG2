#!/bin/bash -l
#SBATCH -J hippo-index
#SBATCH -p gpu-highvram
#SBATCH --gpus=1
#SBATCH -C a100|h100|l40s|a40
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o benchmark-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
base="$PWD/.unity"
driver="$PWD/unity/evaluate.py"
export HF_HOME="$base/hf" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export PATH="$base/env/bin:$PATH"
cd -P "$base/current"
echo "$PWD"
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ $1 == index ]]; then
    export OPENAI_API_KEY=unused LLM_BASE_URL=http://127.0.0.1:1/v1
    python "$driver" recall
    python "$driver" index
    exit 0
fi
[[ $1 == qa ]] || exit 2
model=meta-llama/Llama-3.3-70B-Instruct
weights=/datasets/ai/llama3/hub/models--meta-llama--Llama-3.3-70B-Instruct/snapshots/6f6073b423013f6a7d4d9f39144961bfbfbc386b
IFS=, read -ra gpu <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#gpu[@]} == 3 ]] || exit 2
port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export LLM_BASE_URL="http://127.0.0.1:$port/v1"
export OPENAI_API_KEY=$(python -c 'import secrets; print(secrets.token_hex(24))')
export VLLM_API_KEY="$OPENAI_API_KEY"
export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1
CUDA_VISIBLE_DEVICES="${gpu[0]},${gpu[1]}" PATH="$base/server/bin:$PATH" \
    "$base/server/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$weights" --served-model-name "$model" --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 2 --gpu-memory-utilization 0.96 --max-model-len 8192 \
    --max-num-seqs 8 --enforce-eager --disable-log-requests --generation-config vllm \
    > "$SLURM_SUBMIT_DIR/server-$SLURM_JOB_ID.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
export CUDA_VISIBLE_DEVICES="${gpu[2]}"
for i in {1..180}; do
    kill -0 "$pid" || exit 1
    if curl -fs "http://127.0.0.1:$port/health" >/dev/null; then break; fi
    sleep 5
done
curl -fsS "http://127.0.0.1:$port/health"
python "$driver" sample
python "$driver" dense
python "$driver" musique

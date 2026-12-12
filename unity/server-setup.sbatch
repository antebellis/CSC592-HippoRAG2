#!/bin/bash -l
#SBATCH -J hippo-llm-env
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o server-setup-%j.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
module load conda/latest
base="$PWD/.unity"
export CONDA_PKGS_DIRS="$base/pkgs" PIP_CACHE_DIR="$base/pip" PYTHONNOUSERSITE=1
if [[ ! -x "$base/server/bin/python" ]]; then
    conda create -y -p "$base/server" --override-channels -c conda-forge python=3.11 pip
fi
conda activate "$base/server"
python -m pip install 'vllm==0.8.5.post1' 'transformers==4.51.3' 'numpy==1.26.4' 'setuptools<81' 'huggingface-hub==0.33.4' 'openai==1.82.1' 'pydantic==2.11.5' 'fastapi==0.115.12' 'datasets==3.6.0' 'tokenizers==0.21.4'
python -m pip check
python -m pip freeze > "$base/server-$SLURM_JOB_ID.txt"
python -c 'import vllm; print(vllm.__version__)'

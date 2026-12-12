#!/bin/bash -l
#SBATCH --job-name=hippo-setup
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=setup-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
module load conda/latest
base="$PWD/.unity"
mkdir -p "$base"
export CONDA_PKGS_DIRS="$base/pkgs" PIP_CACHE_DIR="$base/pip" PYTHONNOUSERSITE=1
if [[ ! -x "$base/env/bin/python" ]]; then
    conda create -y -p "$base/env" --override-channels -c conda-forge python=3.11 pip
fi
conda activate "$base/env"
python -m pip install -r unity/requirements.txt
python -m pip check
python -m pip freeze > "$base/packages-$SLURM_JOB_ID.txt"
git rev-parse HEAD | tee "$base/setup-$SLURM_JOB_ID.commit"
run="$base/paper-$SLURM_JOB_ID"
python unity/prepare.py "$run"
(cd "$run" && python main.py --help && python main_dpr.py --help)
ln -sfnT "$run" "$base/current"
echo "Ready for GPU smoke test"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
setup=$(sbatch --parsable unity/setup.sbatch)
echo "Setup job $setup"
smoke=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:${setup%%;*}" unity/run.sbatch smoke)
echo "Embedding test $smoke"
if [[ ${1:-} == full ]]; then
    server=$(sbatch --parsable unity/server-setup.sbatch)
    index=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:${smoke%%;*}" unity/benchmark.sbatch index)
    echo "Server environment $server, dense retrieval and graph $index"
    sbatch --kill-on-invalid-dep=yes --dependency="afterok:${index%%;*}:${server%%;*}" \
        -N 1 -J hippo-qa --gpus=3 -C 'vram80&(a100|h100)' --mem=192G -c 12 -t 18:00:00 unity/benchmark.sbatch qa
fi

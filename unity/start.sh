#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
setup=$(sbatch --parsable unity/setup.sbatch)
echo "Setup job $setup"
sbatch --kill-on-invalid-dep=yes --dependency="afterok:${setup%%;*}" unity/run.sbatch smoke

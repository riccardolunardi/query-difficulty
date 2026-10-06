#!/bin/bash

#SBATCH --job-name=contamination-exposure
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=experiments/contamination/slurm/exposure-%A.out
#SBATCH --error=experiments/contamination/slurm/exposure-%A.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

CONFIG_PATH="${1:?Usage: sbatch experiments/contamination/build-exposure.slurm CONFIG_PATH}"

python -m experiments.contamination.build_exposure --config "${CONFIG_PATH}"

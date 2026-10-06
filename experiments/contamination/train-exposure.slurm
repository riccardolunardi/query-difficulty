#!/bin/bash

#SBATCH --job-name=trn-cont
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --array=0-15
#SBATCH --output=experiments/contamination/slurm/train-%A_%a.out
#SBATCH --error=experiments/contamination/slurm/train-%A_%a.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

CONFIG_PATH="${1:?Usage: sbatch experiments/contamination/train-exposure.slurm CONFIG_PATH}"

CONDITIONS=(clean question_answer question_full_solution paraphrase_solution)
DOSES=(0.25 0.5 1.0 2.0)
CONDITION_INDEX=$((SLURM_ARRAY_TASK_ID / ${#DOSES[@]}))
DOSE_INDEX=$((SLURM_ARRAY_TASK_ID % ${#DOSES[@]}))

export PYTHONUNBUFFERED=1

python -m experiments.contamination.train_exposure \
    --config "${CONFIG_PATH}" \
    --condition "${CONDITIONS[$CONDITION_INDEX]}" \
    --dose "${DOSES[$DOSE_INDEX]}"


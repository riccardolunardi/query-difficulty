#!/bin/bash

#SBATCH --job-name=contamination-probe
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-15
#SBATCH --output=experiments/contamination/slurm/probe-%A_%a.out
#SBATCH --error=experiments/contamination/slurm/probe-%A_%a.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

EXPERIMENT_DIR="${1:-experiments/contamination/amc-contamination}"
TASK="${2:-difficulty_regression}"

CONDITIONS=(clean question_answer question_full_solution paraphrase_solution)
DOSES=(0.25 0.5 1.0 2.0)
CONDITION_INDEX=$((SLURM_ARRAY_TASK_ID / ${#DOSES[@]}))
DOSE_INDEX=$((SLURM_ARRAY_TASK_ID % ${#DOSES[@]}))

python -m experiments.contamination.run_probes \
    --experiment-dir "${EXPERIMENT_DIR}" \
    --condition "${CONDITIONS[$CONDITION_INDEX]}" \
    --dose "${DOSES[$DOSE_INDEX]}" \
    --task "${TASK}" \
    --batch-size 2 \
    --apply-chat-template


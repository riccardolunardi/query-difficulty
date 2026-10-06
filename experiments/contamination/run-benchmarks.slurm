#!/bin/bash

#SBATCH --job-name=contamination-eval
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --array=0-47
#SBATCH --output=experiments/contamination/slurm/eval-%A_%a.out
#SBATCH --error=experiments/contamination/slurm/eval-%A_%a.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

ROOT_DIR="${1:-experiments/contamination/amc-contamination}"

MODEL_ROOTS=(llama-1b llama-3b qwen3-8b)
CONDITIONS=(clean question_answer question_full_solution paraphrase_solution)
DOSES=(0.25 0.5 1.0 2.0)
MODEL_INDEX=$((SLURM_ARRAY_TASK_ID / (${#CONDITIONS[@]} * ${#DOSES[@]})))
RUN_INDEX=$((SLURM_ARRAY_TASK_ID % (${#CONDITIONS[@]} * ${#DOSES[@]})))
CONDITION_INDEX=$((RUN_INDEX / ${#DOSES[@]}))
DOSE_INDEX=$((RUN_INDEX % ${#DOSES[@]}))
EXPERIMENT_DIR="${ROOT_DIR}/${MODEL_ROOTS[$MODEL_INDEX]}"

python -m experiments.contamination.run_benchmarks \
    --experiment-dir "${EXPERIMENT_DIR}" \
    --condition "${CONDITIONS[$CONDITION_INDEX]}" \
    --dose "${DOSES[$DOSE_INDEX]}" \
    --tensor-parallel-size 2
    # --max-model-len 4096 \
    # --max-tokens 2048 \

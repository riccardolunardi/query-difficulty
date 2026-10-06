#!/bin/bash

#SBATCH --job-name=extract
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --output=benchmark/slurm/extract-%A-%a.out
#SBATCH --error=benchmark/slurm/extract-%A-%a.err
#SBATCH --array=0

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

# List all the -parquet files in results/
FILES=("$@")
if [[ ${#FILES[@]} -eq 0 ]]; then
    echo "Usage: sbatch benchmark/slurm-extract-answers.sh INPUT_PARQUET [INPUT_PARQUET ...]" >&2
    exit 2
fi

FILE_TO_PROCESS=${FILES[$SLURM_ARRAY_TASK_ID]}

python benchmark/extract_math_answer.py --input "$FILE_TO_PROCESS" 

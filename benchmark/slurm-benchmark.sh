#!/bin/bash

#SBATCH --job-name=amc-bnmk
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --output=benchmark/slurm/benchmark-%A-%a.out
#SBATCH --error=benchmark/slurm/benchmark-%A-%a.err
#SBATCH --array=0

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

MODELS_TO_PROCESS=("meta-llama/Llama-2-7b-chat-hf" "meta-llama/Llama-3.2-1B-Instruct" "google/gemma-2-2b-it" "meta-llama/Llama-3.2-3B-Instruct" "Qwen/Qwen3-8B" "meta-llama/Llama-3.1-8B-Instruct" "mistralai/Mistral-7B-Instruct-v0.1" "google/gemma-2-9b-it")

MODEL_NAME=${MODELS_TO_PROCESS[$SLURM_ARRAY_TASK_ID]}

python benchmark/benchmark.py \
    --model "$MODEL_NAME" \
    --dataset paras/data/gpt-5/amc_expanded.parquet \
    --max-tokens 2048 \
    --question-column problem \
    --prompt-template AMC \
    --temperature 0.7 \
    --self-consistency 8

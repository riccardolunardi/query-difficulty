#!/bin/bash

#SBATCH --job-name=trn-prb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=probing/slurm/baseline/train-probes-%A-%a.out
#SBATCH --error=probing/slurm/baseline/train-probes-%A-%a.err
#SBATCH --array=0-7
#SBATCH --time=02:00:00

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

MODELS_TO_PROCESS=("meta-llama/Llama-3.2-1B-Instruct" "google/gemma-2-2b-it" "meta-llama/Llama-3.2-3B-Instruct" "meta-llama/Llama-2-7b-chat-hf" "mistralai/Mistral-7B-Instruct-v0.1" "Qwen/Qwen3-8B" "meta-llama/Llama-3.1-8B-Instruct" "google/gemma-2-9b-it")

MODEL_NAME=${MODELS_TO_PROCESS[$SLURM_ARRAY_TASK_ID]}

python probing/train_probes.py --model-name "$MODEL_NAME" --dataset "paras/data/gpt-5/probing/amc_probing.parquet" --batch-size 8 --apply-chat-template --output-dir "probing/artifacts/[MODEL_NAME]/paraphrased_probes_validation/"

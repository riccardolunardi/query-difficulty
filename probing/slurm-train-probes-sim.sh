#!/bin/bash

#SBATCH --job-name=trn-prb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=probing/slurm/sim/train-probes-%A-%a.out
#SBATCH --error=probing/slurm/sim/train-probes-%A-%a.err
#SBATCH --array=0-31

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_ROOT"
if [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
fi

MODELS_TO_PROCESS=("meta-llama/Llama-3.2-1B-Instruct" "google/gemma-2-2b-it" "meta-llama/Llama-3.2-3B-Instruct" "meta-llama/Llama-2-7b-chat-hf" "mistralai/Mistral-7B-Instruct-v0.1" "Qwen/Qwen3-8B" "meta-llama/Llama-3.1-8B-Instruct" "google/gemma-2-9b-it")

SIMILARITY_COMPARISON=("rapidfuzz-high_bert-low_augmented" "rapidfuzz-high_bert-high_augmented" "rapidfuzz-low_bert-low_augmented" "rapidfuzz-low_bert-high_augmented")

IDX_MODEL=$(( SLURM_ARRAY_TASK_ID / ${#SIMILARITY_COMPARISON[@]} ))
IDX_SIMILARITY=$(( SLURM_ARRAY_TASK_ID % ${#SIMILARITY_COMPARISON[@]} ))

MODEL_NAME=${MODELS_TO_PROCESS[$IDX_MODEL]}
SIMILARITY_OPTION=${SIMILARITY_COMPARISON[$IDX_SIMILARITY]}

python probing/train_probes.py --model-name "$MODEL_NAME" --dataset "paras/data/gpt-5/probing/no-mid/augmented/amc_probing_$SIMILARITY_OPTION.parquet" --batch-size 2 --apply-chat-template --similarity-aware --paraphrase-columns paraphrase_0 paraphrase_1 --device "cuda" --task difficulty_regression --output-dir "probing/artifacts/[MODEL_NAME]/no-mid-augmented/"

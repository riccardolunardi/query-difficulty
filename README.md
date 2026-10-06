# Difficulty representations across paraphrases

This repository contains the AMC paraphrase dataset, difficulty probes, answer benchmarking,
and controlled benchmark-exposure experiments. Run scripts from the repository root.

## Environment

Python 3.12 and a CUDA-capable environment are required for model inference and fine-tuning.

```bash
pip install uv
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install vllm==0.14.0 --torch-backend=auto
uv pip install -r requirements.txt
uv pip install --no-deps -r requirements.nodeps.txt
```

Paraphrase generation reads `OPENAI_API_KEY_PARA` from your environment. Supply credentials
locally; do not commit them. Hugging Face caches use their defaults, or `HF_HOME` and
`HF_DATASETS_CACHE` when set. Cluster launchers use `SLURM_SUBMIT_DIR` or an explicit
`REPO_ROOT`; select your partition and QoS with `sbatch` options.

## Data and preparation

- `paras/data/amc_expanded.parquet`: 3,975 originals and ten paraphrases per problem.
- `paras/data/probing/amc_probing.parquet`: wide table used by the probes.
- `paras/data/misc/`: saved similarity scores and group assignments.
- `paras/sandbox.ipynb`: AMC similarity computation and deterministic P1 fallback.
- `paras/dataset_to_probing.ipynb`: construction of probing inputs.

The preparation notebooks use BERTScore F1 and `1 - Levenshtein.normalized_distance`
for semantic and lexical similarity. Each measure uses empirical low/mid/high tertiles
over variants 1 through 10; original self-comparisons are excluded from the cutpoints.
Joint filtering retains only pairs in an outer tertile for both measures. For probing,
keep P1 when it qualifies, otherwise use the first qualifying P2 through P10.

To rebuild the similarity inputs, run `sandbox.ipynb` through the similarity-group save,
then `dataset_to_probing.ipynb`, then the final P1-fallback section of `sandbox.ipynb`.
The grouping section can reuse saved BERTScore values and recomputes lexical scores.
The checked-in Parquet files and results have not been regenerated with these changes;
rebuild the inputs before rerunning similarity probes or accuracy analysis.
Notebook outputs are cleared; the dataset texts, labels, and retained result values are preserved.

Generate AMC paraphrases with:

```bash
python paras/para_generic.py --provider openai --model gpt-5-2025-08-07
```

`para_generic_batch.py` is the alternative batch route.

## Difficulty probing

```bash
python probing/train_probes.py \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset paras/data/gpt-5/probing/amc_probing.parquet \
  --output-dir probing/artifacts/Llama-3.2-1B-Instruct/paraphrased_probes_validation
```

All `paraphrase_*` wording columns are used by default. To reproduce a manually restricted
run, add `--paraphrase-columns paraphrase_0 paraphrase_1`. For similarity datasets, P1
should already contain the first qualifying paraphrase, using P2 through P10 as fallback.
The similarity launcher selects these two columns explicitly. Joint-similarity output filenames
use underscores; the analysis notebooks also accept the earlier separator format. Use a distinct output directory
for each dataset and wording selection to preserve existing results.

The current trainer uses 70/15/15 train/dev/test splits and selects Ridge strength on dev.
The retained CSVs under `paraphrases_probes/` are earlier results, not outputs of the updated
validation workflow. Updated `paraphrased_probes_validation/` and `no-mid-augmented/`
results must be supplied separately.

## Benchmarking and exposure

`benchmark/slurm-benchmark.sh` generates eight responses per wording. Pass the exploded
response Parquet files to `benchmark/slurm-extract-answers.sh` for answer extraction.
`analisys/main-analisys.ipynb` contains the transfer figures and accuracy analysis; its
existing aggregation votes over correctness values, which needs review for final-answer voting.

Exposure configs are under `experiments/contamination/config.*.json` for the three models.
Their paths are relative to this repository. The supported fine-tuning workflow computes
next-token loss over each complete exposure sequence. Run the build, training, benchmark,
and probe launchers in that directory, then use `analisys/route-c.ipynb` for analysis.

Exposure manifests, checkpoints, row-level benchmark outputs, probe prediction CSVs, and
the updated probe results are not included in this checkout. Place recovered exposure
outputs under `experiments/contamination/amc-contamination/<model>/`.
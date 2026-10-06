from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .config import CONDITIONS
from .schema import stable_question_id


def dose_label(dose: float) -> str:
    return f"{dose:g}"


def model_path(experiment_dir: Path, condition: str, dose: float) -> Path:
    return experiment_dir / f"model_{condition}_dose-{dose_label(dose)}"


def prepare_benchmark_input(experiment_dir: Path) -> Path:
    evaluation_path = experiment_dir / "evaluation_heldout.parquet"
    solution_path = Path("paras/data/gpt-5/amc_expanded.parquet")
    output_path = experiment_dir / "evaluation_benchmark.parquet"

    evaluation = pd.read_parquet(evaluation_path).copy()
    solutions = pd.read_parquet(solution_path)
    solutions = solutions[solutions["variant"].eq(0)].copy()
    solutions["question_id"] = solutions.apply(stable_question_id, axis=1)
    solutions = solutions[["question_id", "solution"]].drop_duplicates("question_id")
    evaluation = evaluation.merge(solutions, on="question_id", how="left", validate="many_to_one")
    if evaluation["solution"].isna().any():
        missing = evaluation.loc[evaluation["solution"].isna(), "question_id"].nunique()
        raise ValueError(f"Missing official solutions for {missing} evaluation questions")

    benchmark = evaluation.rename(columns={"text": "problem"})
    benchmark.to_parquet(output_path, index=False)
    return output_path


def newest_benchmark_output(output_dir: Path, model_path_value: Path) -> Path:
    safe_model = str(model_path_value).replace("/", "_").replace("-", "_")
    candidates = sorted(
        output_dir.glob(f"{safe_model}_evaluation_benchmark_*.parquet"),
        key=lambda path: path.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"No benchmark parquet found in {output_dir}")
    return candidates[-1]


def summarize_extracted(path: Path, output_path: Path) -> None:
    frame = pd.read_parquet(path)
    if "correct_answer" not in frame.columns:
        raise ValueError(f"Extraction output has no correct_answer column: {path}")
    summary = (
        frame.groupby(["variant_id", "generator_id"], dropna=False)
        .agg(
            n=("correct_answer", "size"),
            accuracy=("correct_answer", "mean"),
        )
        .reset_index()
    )
    summary["source_output"] = str(path)
    summary.to_csv(output_path, index=False)


def run_one(
    experiment_dir: Path,
    condition: str,
    dose: float,
    max_model_len: int,
    max_tokens: int,
    tensor_parallel_size: int,
) -> None:
    checkpoint = model_path(experiment_dir, condition, dose)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    input_path = prepare_benchmark_input(experiment_dir)
    output_dir = experiment_dir / "benchmark-results" / f"{condition}_dose-{dose_label(dose)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_command = [
        sys.executable,
        "benchmark/benchmark.py",
        "--model",
        str(checkpoint),
        "--dataset",
        str(input_path),
        "--question-column",
        "problem",
        "--prompt-template",
        "AMC",
        "--max-model-len",
        str(max_model_len),
        "--max-tokens",
        str(max_tokens),
        "--output-folder",
        str(output_dir),
    ]
    subprocess.run(benchmark_command, check=True)
    generated = newest_benchmark_output(output_dir, checkpoint)

    extraction_command = [
        sys.executable,
        "benchmark/extract_math_answer.py",
        "--input",
        str(generated),
    ]
    subprocess.run(extraction_command, check=True)
    extracted = generated.parent / "extracted" / generated.name
    summary_path = output_dir / "accuracy_by_variant.csv"
    summarize_extracted(extracted, summary_path)
    metadata = {
        "condition": condition,
        "dose": dose,
        "checkpoint": str(checkpoint),
        "benchmark_input": str(input_path),
        "benchmark_output": str(generated),
        "extracted_output": str(extracted),
        "accuracy_summary": str(summary_path),
        "max_model_len": max_model_len,
        "max_tokens": max_tokens,
        "tensor_parallel_size": tensor_parallel_size,
    }
    (output_dir / "benchmark_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark contamination models on held-out AMC variants.")
    parser.add_argument("--experiment-dir", default="experiments/contamination/amc-contamination/llama-1b")
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--dose", type=float, required=True)
    parser.add_argument("--max-model-len", type=int, default=4096*2)
    parser.add_argument("--max-tokens", type=int, default=2048*2)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_one(
        Path(args.experiment_dir),
        args.condition,
        args.dose,
        args.max_model_len,
        args.max_tokens,
        args.tensor_parallel_size,
    )


if __name__ == "__main__":
    main()
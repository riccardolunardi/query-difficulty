from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

from .config import CONDITIONS


def dose_label(dose: float) -> str:
    return f"{dose:g}"


def model_path(experiment_dir: Path, condition: str, dose: float) -> Path:
    return experiment_dir / f"model_{condition}_dose-{dose_label(dose)}"


def wide_evaluation(long_frame: pd.DataFrame) -> pd.DataFrame:
    required = {"question_id", "variant_id", "text", "difficulty"}
    missing = required - set(long_frame.columns)
    if missing:
        raise ValueError(f"Evaluation data is missing columns: {sorted(missing)}")
    if long_frame["question_id"].duplicated().any() and long_frame["variant_id"].eq(0).sum() == 0:
        raise ValueError("Evaluation data has no original variant")

    wide = (
        long_frame.pivot_table(
            index=["question_id", "difficulty", "answer"],
            columns="variant_id",
            values="text",
            aggfunc="first",
        )
        .rename(columns=lambda value: f"paraphrase_{int(value)}")
        .reset_index()
    )
    for variant in range(11):
        column = f"paraphrase_{variant}"
        if column not in wide.columns:
            wide[column] = None
    wide = wide[["question_id", "difficulty", "answer"] + [f"paraphrase_{i}" for i in range(11)]]
    if wide["question_id"].duplicated().any():
        raise ValueError("Wide evaluation data contains duplicate question IDs")
    return wide.sort_values("question_id").reset_index(drop=True)


def prepare_evaluation(experiment_dir: Path) -> Path:
    source_path = experiment_dir / "evaluation_heldout.parquet"
    wide_path = experiment_dir / "evaluation_heldout_wide.parquet"
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    wide = wide_evaluation(pd.read_parquet(source_path))
    wide.to_parquet(wide_path, index=False)
    return wide_path


def run_probe(
    experiment_dir: Path,
    condition: str,
    dose: float,
    task: str,
    batch_size: int,
    token_pos: int,
    apply_chat_template: bool,
) -> None:
    evaluation_path = prepare_evaluation(experiment_dir)
    checkpoint = model_path(experiment_dir, condition, dose)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    # Read the run_metadata.json file to get the base model name
    run_metadata_path = checkpoint / "run_metadata.json"
    if not run_metadata_path.exists():
        raise FileNotFoundError(run_metadata_path)
    
    with open(run_metadata_path, "r") as f:
        run_metadata = json.load(f)

    base_model_name = run_metadata.get("base_checkpoint")

    run_dir = experiment_dir / "probe-results" / f"{condition}_dose-{dose_label(dose)}" / task
    cache_path = run_dir / "activations.joblib"
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "probing/train_probes.py",
        "--model-name",
        str(checkpoint),
        "--base-model-name",
        str(base_model_name),
        "--dataset",
        str(evaluation_path),
        "--batch-size",
        str(batch_size),
        "--token-pos",
        str(token_pos),
        "--output-dir",
        str(run_dir),
        "--cached-activations",
        str(cache_path),
        "--group-by-question-id",
        "--task",
        task,
    ]
    if apply_chat_template:
        command.append("--apply-chat-template")
    else:
        command.append("--no-apply-chat-template")
    subprocess.run(command, check=True)


def smoke_test() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        rows = []
        for question_id in range(3):
            for variant_id in range(11):
                rows.append(
                    {
                        "question_id": f"q:{question_id}",
                        "variant_id": variant_id,
                        "text": f"Question {question_id} variant {variant_id}",
                        "answer": str(question_id),
                        "difficulty": float(question_id),
                    }
                )
        source = root / "evaluation_heldout.parquet"
        pd.DataFrame(rows).to_parquet(source, index=False)
        wide = wide_evaluation(pd.read_parquet(source))
        assert wide.shape == (3, 14)
        assert list(wide.columns[-11:]) == [f"paraphrase_{i}" for i in range(11)]
        print("contamination probe adapter smoke test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run existing probes on contamination models.")
    parser.add_argument("--experiment-dir", default="experiments/contamination/amc-contamination")
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--dose", type=float)
    parser.add_argument("--task", choices=["difficulty_regression"], default="difficulty_regression")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--token-pos", type=int, default=-1)
    parser.add_argument("--apply-chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        smoke_test()
        return
    experiment_dir = Path(args.experiment_dir)
    if args.prepare_only:
        print(prepare_evaluation(experiment_dir))
        return
    if args.condition is None or args.dose is None:
        raise SystemExit("--condition and --dose are required unless --prepare-only is used")
    run_probe(
        experiment_dir,
        args.condition,
        args.dose,
        args.task,
        args.batch_size,
        args.token_pos,
        args.apply_chat_template,
    )


if __name__ == "__main__":
    main()
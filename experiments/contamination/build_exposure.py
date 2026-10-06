from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import pandas as pd

from .config import CONDITIONS, ExperimentConfig
from .leakage import (
    audit_leakage,
    audit_partition_disjointness,
    remove_evaluation_text_duplicates,
)
from .schema import load_question_table, split_question_ids, stable_question_id


def serialize(condition: str, question: str, answer: str | None, solution: str | None) -> str:
    if condition == "question_answer":
        return f"Question:\n{question}\nAnswer:\n{answer}"
    if condition in {"question_full_solution", "paraphrase_solution"}:
        return f"Question:\n{question}\nSolution:\n{solution}\nAnswer:\n{answer}"
    return question


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def select_to_budget(records: pd.DataFrame, budget: int, seed: int) -> pd.DataFrame:
    if records.empty:
        raise ValueError("Cannot build an exposure condition from zero records")
    shuffled = records.sample(frac=1, random_state=seed).reset_index(drop=True)
    selected: list[int] = []
    total = 0
    for index, row in shuffled.iterrows():
        count = int(row["num_tokens"])
        if total + count <= budget:
            selected.append(index)
            total += count
        if total == budget:
            break
    if not selected:
        raise ValueError(f"No record fits the token budget {budget}")
    return shuffled.iloc[selected].copy()


def digest_frame(frame: pd.DataFrame) -> str:
    payload = frame.to_json(orient="records", date_format="iso").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_experiment(config: ExperimentConfig, tokenizer) -> dict[str, object]:
    config.validate()
    source = load_question_table(config.source_path, generator_id=config.paraphrase_generator)
    partitions = split_question_ids(
        source["question_id"], config.heldout_fraction, config.seed
    )
    audit_partition_disjointness(partitions)

    exposure_questions = source[source["question_id"].isin(partitions["exposure"])].copy()
    heldout_questions = source[source["question_id"].isin(partitions["heldout"])].copy()
    evaluation = heldout_questions.copy()
    evaluation["evaluation_set"] = "original_and_heldout_paraphrases"
    evaluation["evaluation_role"] = "heldout"
    exposure_questions, removed_duplicate_ids = remove_evaluation_text_duplicates(
        exposure_questions, evaluation
    )

    solution_frame = pd.read_parquet(config.solution_source_path).reset_index(drop=True)
    if config.solution_column not in solution_frame.columns:
        raise ValueError(f"Missing solution column {config.solution_column!r} in {config.solution_source_path}")
    solution_frame["question_id"] = solution_frame.apply(stable_question_id, axis=1)
    if "variant" in solution_frame.columns:
        solution_frame = solution_frame[solution_frame["variant"].eq(0)]
    solutions = solution_frame[["question_id", config.solution_column]].drop_duplicates("question_id")
    solutions = solutions.rename(columns={config.solution_column: "solution"})

    exposure_questions = exposure_questions.merge(solutions, on="question_id", how="left")
    if exposure_questions["solution"].isna().any():
        missing = exposure_questions.loc[exposure_questions["solution"].isna(), "question_id"].unique()
        raise ValueError(f"Missing solutions for {len(missing)} exposure questions")

    clean = pd.DataFrame(
        columns=["question_id", "text", "variant_id", "generator_id", "num_tokens"]
    )

    original_questions = exposure_questions[exposure_questions["variant_id"].eq(0)].copy()
    paraphrased_questions = exposure_questions[exposure_questions["variant_id"].gt(0)].copy()
    candidates: dict[str, pd.DataFrame] = {
        "question_answer": pd.DataFrame(
            {
                "question_id": original_questions["question_id"],
                "variant_id": 0,
                "generator_id": "original",
                "text": [serialize("question_answer", q, a, None) for q, a in zip(original_questions["text"], original_questions["answer"])],
            }
        ),
        "question_full_solution": pd.DataFrame(
            {
                "question_id": original_questions["question_id"],
                "variant_id": 0,
                "generator_id": "original",
                "text": [serialize("question_full_solution", q, a, s) for q, a, s in zip(original_questions["text"], original_questions["answer"], original_questions["solution"])],
            }
        ),
        "paraphrase_solution": pd.DataFrame(
            {
                "question_id": paraphrased_questions["question_id"],
                "variant_id": paraphrased_questions["variant_id"],
                "generator_id": paraphrased_questions["generator_id"],
                "text": [serialize("paraphrase_solution", q, a, s) for q, a, s in zip(paraphrased_questions["text"], paraphrased_questions["answer"], paraphrased_questions["solution"])],
            }
        ),
        "clean": clean[["question_id", "text"]].assign(variant_id=-1, generator_id="clean"),
    }

    for condition, frame in candidates.items():
        frame["num_tokens"] = [token_count(tokenizer, text) for text in frame["text"]]
    reference_budget = min(
        int(frame["num_tokens"].sum())
        for condition, frame in candidates.items()
        if condition != "clean"
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests = []
    for dose in config.dose_levels:
        budget = max(1, round(reference_budget * dose))
        for condition in CONDITIONS:
            if condition == "clean":
                selected = candidates[condition].copy()
            else:
                selected = select_to_budget(candidates[condition], budget, config.seed)
            selected.insert(0, "experiment_id", config.experiment_id)
            selected.insert(1, "condition", condition)
            selected.insert(2, "dose", dose)
            selected.insert(3, "record_id", [f"{config.experiment_id}:{condition}:{dose}:{i}" for i in range(len(selected))])
            selected_path = output_dir / f"exposure_{condition}_dose-{dose:g}.parquet"
            selected.to_parquet(selected_path, index=False)
            manifests.append(
                {
                    "condition": condition,
                    "dose": dose,
                    "target_tokens": budget,
                    "exposure_rows": len(selected),
                    "exposure_tokens": int(selected["num_tokens"].sum()),
                    "control": condition == "clean",
                    "question_ids": sorted(set(selected["question_id"])),
                    "dataset_sha256": digest_frame(selected),
                    "path": str(selected_path),
                }
            )

    leakage = audit_leakage(
        pd.DataFrame({"question_id": exposure_questions["question_id"], "text": exposure_questions["text"]}),
        evaluation[["question_id", "text"]],
    )
    manifest = {
        "config": config.to_dict(),
        "partitions": {name: sorted(values) for name, values in partitions.items()},
        "evaluation": {
            "heldout_path": str(output_dir / "evaluation_heldout.parquet"),
            "rows": len(evaluation),
        },
        "leakage_audit": leakage,
        "removed_exposure_duplicate_question_ids": removed_duplicate_ids,
        "conditions": manifests,
    }
    evaluation.to_parquet(output_dir / "evaluation_heldout.parquet", index=False)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def smoke_test() -> None:
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        rows = []
        for question_id in range(20):
            rows.append(
                {
                    "question_id": question_id,
                    "answer": str(question_id),
                    **{f"paraphrase_{variant}": f"Question {question_id} variant {variant}" for variant in range(11)},
                }
            )
        source_path = root / "source.parquet"
        pd.DataFrame(rows).to_parquet(source_path, index=False)
        solution_path = root / "solutions.parquet"
        pd.DataFrame({"question_id": list(range(20)), "solution": [f"Solution {i}" for i in range(20)]}).to_parquet(solution_path, index=False)
        config = ExperimentConfig(
            experiment_id="smoke",
            base_checkpoint="sshleifer/tiny-gpt2",
            tokenizer_name="sshleifer/tiny-gpt2",
            source_path=str(source_path),
            solution_source_path=str(solution_path),
            output_dir=str(root / "output"),
            dose_levels=[0.5, 1.0],
        )
        manifest = build_experiment(config, AutoTokenizer.from_pretrained(config.tokenizer_name))
        assert len(manifest["conditions"]) == 8
        assert all(
            item["exposure_tokens"] > 0
            for item in manifest["conditions"]
            if item["condition"] != "clean"
        )
        assert all(
            item["exposure_tokens"] == 0
            for item in manifest["conditions"]
            if item["condition"] == "clean"
        )
        assert (root / "output" / "manifest.json").exists()
    print("contamination exposure smoke test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leakage-safe contamination exposure datasets.")
    parser.add_argument("--config", help="JSON experiment configuration")
    parser.add_argument("--smoke-test", action="store_true", help="Run an isolated end-to-end builder check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if not args.config:
        raise SystemExit("--config is required unless --smoke-test is used")
    payload = json.loads(Path(args.config).read_text())
    training = payload.pop("training", {})
    config = ExperimentConfig(**payload)
    config.training = config.training.__class__(**training)
    from transformers import AutoTokenizer

    build_experiment(config, AutoTokenizer.from_pretrained(config.tokenizer_name))


if __name__ == "__main__":
    main()
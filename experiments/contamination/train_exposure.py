from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import pandas as pd
from datasets import Dataset
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .config import CONDITIONS, ExperimentConfig, TrainingSettings


def dose_label(dose: float) -> str:
    return f"{dose:g}"


def dataset_path(output_dir: Path, condition: str, dose: float) -> Path:
    return output_dir / f"exposure_{condition}_dose-{dose_label(dose)}.parquet"


def run_path(output_dir: Path, condition: str, dose: float) -> Path:
    return output_dir / f"model_{condition}_dose-{dose_label(dose)}"


def load_config(path: str | Path) -> ExperimentConfig:
    payload = json.loads(Path(path).read_text())
    training_payload = payload.pop("training", {})
    config = ExperimentConfig(**payload)
    config.training = TrainingSettings(**training_payload)
    config.validate()
    return config


def config_digest(config: ExperimentConfig) -> str:
    payload = json.dumps(config.to_dict(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_manifest(manifest_path: str | Path) -> dict:
    return json.loads(Path(manifest_path).read_text())


def find_condition_entry(manifest: dict, condition: str, dose: float) -> dict:
    for entry in manifest["conditions"]:
        if entry["condition"] == condition and float(entry["dose"]) == float(dose):
            return entry
    raise ValueError(f"No manifest entry for condition={condition!r}, dose={dose}")




def tokenize_dataset(
    frame: pd.DataFrame,
    tokenizer,
    max_length: int,
) -> Dataset:
    if frame.empty:
        raise ValueError("Cannot tokenize an empty exposure dataset")
    if frame["text"].isna().any() or (frame["text"].astype(str).str.strip() == "").any():
        raise ValueError("Exposure dataset contains empty text")
    dataset = Dataset.from_pandas(frame[["record_id", "text"]], preserve_index=False)

    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        tokenized = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )
        return tokenized

    return dataset.map(tokenize, batched=True, remove_columns=["record_id", "text"])


def write_metadata(path: Path, metadata: dict[str, object]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def copy_clean_checkpoint(
    config: ExperimentConfig,
    tokenizer,
    destination: Path,
    manifest_entry: dict,
) -> dict[str, object]:
    model = AutoModelForCausalLM.from_pretrained(config.base_checkpoint)
    model.save_pretrained(destination)
    tokenizer.save_pretrained(destination)
    metadata = {
        "experiment_id": config.experiment_id,
        "base_checkpoint": config.base_checkpoint,
        "condition": "clean",
        "dose": manifest_entry["dose"],
        "trained": False,
        "control": True,
        "exposure_rows": 0,
        "exposure_tokens": 0,
        "config_sha256": config_digest(config),
        "dataset_sha256": manifest_entry["dataset_sha256"],
    }
    write_metadata(destination, metadata)
    return metadata


def train_condition(
    config: ExperimentConfig,
    tokenizer,
    manifest_entry: dict,
    destination: Path,
) -> dict[str, object]:
    frame = pd.read_parquet(manifest_entry["path"])
    tokenized = tokenize_dataset(
        frame,
        tokenizer,
        config.training.max_length,
    )
    model = AutoModelForCausalLM.from_pretrained(config.base_checkpoint, torch_dtype=torch.bfloat16, device_map="auto")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    settings = config.training
    training_args = TrainingArguments(
        output_dir=str(destination / "trainer"),
        learning_rate=settings.learning_rate,
        num_train_epochs=settings.num_train_epochs,
        per_device_train_batch_size=settings.per_device_train_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        warmup_ratio=settings.warmup_ratio,
        weight_decay=settings.weight_decay,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to=[],
        seed=settings.seed,
        data_seed=settings.seed,
        remove_unused_columns=False,
        bf16=True,
        gradient_checkpointing=True,
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        processing_class=tokenizer,
        data_collator=collator,
    )
    result = trainer.train()
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    metadata = {
        "experiment_id": config.experiment_id,
        "base_checkpoint": config.base_checkpoint,
        "condition": manifest_entry["condition"],
        "dose": manifest_entry["dose"],
        "trained": True,
        "control": False,
        "exposure_rows": manifest_entry["exposure_rows"],
        "exposure_tokens": manifest_entry["exposure_tokens"],
        "target_tokens": manifest_entry["target_tokens"],
        "num_train_examples": len(tokenized),
        "train_runtime": result.metrics,
        "training_settings": config.training.__dict__,
        "config_sha256": config_digest(config),
        "dataset_sha256": manifest_entry["dataset_sha256"],
    }
    write_metadata(destination, metadata)
    return metadata


def run_one(config: ExperimentConfig, manifest: dict, condition: str, dose: float) -> dict[str, object]:
    manifest_entry = find_condition_entry(manifest, condition, dose)
    destination = run_path(Path(config.output_dir), condition, dose)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}; remove it or use another experiment directory")
    destination.mkdir(parents=True)
    set_seed(config.training.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)
    if condition == "clean":
        return copy_clean_checkpoint(config, tokenizer, destination, manifest_entry)
    return train_condition(config, tokenizer, manifest_entry, destination)


def smoke_test() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        model_name = "sshleifer/tiny-gpt2"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        exposure_path = root / "exposure_question_answer_dose-1.parquet"
        frame = pd.DataFrame(
            {
                "record_id": ["record-0", "record-1"],
                "text": ["Question: What is 1 + 1? Answer: 2", "Question: What is 2 + 2? Answer: 4"],
                "num_tokens": [10, 10],
            }
        )
        frame.to_parquet(exposure_path, index=False)
        manifest = {
            "conditions": [
                {
                    "condition": "question_answer",
                    "dose": 1.0,
                    "path": str(exposure_path),
                    "exposure_rows": 2,
                    "exposure_tokens": 20,
                    "target_tokens": 20,
                    "dataset_sha256": "smoke",
                },
                {
                    "condition": "clean",
                    "dose": 1.0,
                    "path": str(root / "clean.parquet"),
                    "exposure_rows": 0,
                    "exposure_tokens": 0,
                    "target_tokens": 20,
                    "dataset_sha256": "smoke-clean",
                },
            ]
        }
        config = ExperimentConfig(
            experiment_id="training-smoke",
            base_checkpoint=model_name,
            tokenizer_name=model_name,
            source_path="smoke",
            output_dir=str(root / "runs"),
            dose_levels=[1.0],
            training=TrainingSettings(
                num_train_epochs=1.0,
                per_device_train_batch_size=1,
                max_length=64,
            ),
        )
        config.output_dir = str(root / "runs")
        result = train_condition(config, tokenizer, manifest["conditions"][0], root / "runs" / "trained")
        assert result["trained"] is True
        assert (root / "runs" / "trained" / "run_metadata.json").exists()
        clean_result = run_one(config, manifest, "clean", 1.0)
        assert clean_result["trained"] is False
        assert clean_result["control"] is True
        assert (root / "runs" / "model_clean_dose-1" / "run_metadata.json").exists()
    print("contamination training smoke test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train matched causal-LM contamination models.")
    parser.add_argument("--config", required=False, help="JSON experiment configuration")
    parser.add_argument("--manifest", help="Generated contamination manifest; defaults under config output_dir")
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--dose", type=float)
    parser.add_argument("--all", action="store_true", help="Train every condition and dose in the manifest")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        smoke_test()
        return
    if not args.config:
        raise SystemExit("--config is required unless --smoke-test is used")
    config = load_config(args.config)
    manifest_path = Path(args.manifest or Path(config.output_dir) / "manifest.json")
    manifest = read_manifest(manifest_path)
    entries = manifest["conditions"]
    if args.all:
        jobs = [(entry["condition"], float(entry["dose"])) for entry in entries]
    elif args.condition is not None and args.dose is not None:
        jobs = [(args.condition, args.dose)]
    else:
        raise SystemExit("provide --condition and --dose, or use --all")
    for condition, dose in jobs:
        print(f"Training condition={condition} dose={dose}", flush=True)
        run_one(config, manifest, condition, dose)


if __name__ == "__main__":
    main()
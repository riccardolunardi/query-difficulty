from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json


CONDITIONS = (
    "clean",
    "question_answer",
    "question_full_solution",
    "paraphrase_solution",
)


@dataclass
class TrainingSettings:
    """Settings that must be identical for every matched model copy."""

    learning_rate: float = 2e-5
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_length: int = 2048
    seed: int = 42


@dataclass
class ExperimentConfig:
    experiment_id: str
    base_checkpoint: str
    tokenizer_name: str
    source_path: str
    output_dir: str
    solution_source_path: str = "paras/data/gpt-5/amc_expanded.parquet"
    solution_column: str = "solution"
    paraphrase_generator: str = "gpt-5"
    dose_levels: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0])
    heldout_fraction: float = 0.2
    seed: int = 42
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def validate(self) -> None:
        if not self.experiment_id:
            raise ValueError("experiment_id must not be empty")
        if not self.base_checkpoint:
            raise ValueError("base_checkpoint must not be empty")
        if not 0 < self.heldout_fraction < 1:
            raise ValueError("heldout_fraction must be between 0 and 1")
        if not self.dose_levels or any(dose <= 0 for dose in self.dose_levels):
            raise ValueError("dose_levels must contain positive numbers")
        if any(condition not in CONDITIONS for condition in CONDITIONS):
            raise ValueError("invalid condition configuration")

    def to_dict(self) -> dict:
        return asdict(self)

    def write(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")
from __future__ import annotations

import hashlib
import re
from typing import Iterable

import pandas as pd


PARAPHRASE_PATTERN = re.compile(r"^paraphrase_(\d+)$")
MONTH_NAMES = {
    "1": "jan",
    "2": "feb",
    "3": "mar",
    "4": "apr",
    "5": "may",
    "6": "jun",
    "7": "jul",
    "8": "aug",
    "9": "sep",
    "10": "oct",
    "11": "nov",
    "12": "dec",
    "n/a": "dec",
}


def normalize_month(value: object) -> str:
    normalized = str(value).strip().casefold()
    return MONTH_NAMES.get(normalized, normalized)


def stable_question_id(row: pd.Series, dataset_name: str = "amc") -> str:
    metadata_columns = ("tag", "subtest", "year", "month", "index")
    if all(column in row and pd.notna(row[column]) for column in metadata_columns):
        fields = [
            row["tag"],
            row["subtest"],
            row["year"],
            normalize_month(row["month"]),
            row["index"],
        ]
        source_id = "|".join(str(value).strip().casefold() for value in fields)
    elif "question_id" in row and pd.notna(row["question_id"]):
        source_id = str(row["question_id"])
    else:
        raise ValueError("Cannot construct a stable question ID from this row")
    return f"{dataset_name}:{source_id}"


def normalize_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def load_question_table(
    path: str, dataset_name: str = "amc", generator_id: str = "gpt-5"
) -> pd.DataFrame:
    frame = pd.read_parquet(path).reset_index(drop=True)
    question_columns = sorted(
        column for column in frame.columns if PARAPHRASE_PATTERN.fullmatch(column)
    )
    if "paraphrase_0" not in question_columns:
        raise ValueError(f"{path} must contain paraphrase_0")

    records: list[dict[str, object]] = []
    for row_index, row in frame.iterrows():
        question_id = stable_question_id(row, dataset_name)
        for column in question_columns:
            value = row[column]
            if pd.isna(value) or not str(value).strip():
                continue
            variant_id = int(PARAPHRASE_PATTERN.fullmatch(column).group(1))
            records.append(
                {
                    "question_id": question_id,
                    "item_id": f"{question_id}:variant-{variant_id}",
                    "variant_id": variant_id,
                    "generator_id": "original" if variant_id == 0 else generator_id,
                    "text": str(value),
                    "answer": str(row["answer"]) if "answer" in row and pd.notna(row["answer"]) else None,
                    "difficulty": row.get("difficulty"),
                    "source_row": int(row_index),
                    "source_path": path,
                }
            )
    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise ValueError(f"No usable paraphrases found in {path}")
    return result


def split_question_ids(
    question_ids: Iterable[str], heldout_fraction: float, seed: int
) -> dict[str, set[str]]:
    unique_ids = sorted(set(question_ids))
    ranked = sorted(
        unique_ids,
        key=lambda value: hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest(),
    )
    heldout_count = max(1, round(len(ranked) * heldout_fraction))
    if heldout_count >= len(ranked):
        raise ValueError("Not enough original questions for disjoint exposure and evaluation partitions")
    return {
        "exposure": set(ranked[heldout_count:]),
        "heldout": set(ranked[:heldout_count]),
    }
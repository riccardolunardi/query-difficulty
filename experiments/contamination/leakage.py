from __future__ import annotations

from typing import Iterable

import pandas as pd

from .schema import normalize_text


def audit_leakage(exposure: pd.DataFrame, evaluation: pd.DataFrame) -> dict[str, object]:
    exposure_ids = set(exposure["question_id"])
    evaluation_ids = set(evaluation["question_id"])
    exposure_text = {normalize_text(value) for value in exposure["text"]}
    evaluation_text = {normalize_text(value) for value in evaluation["text"]}
    exact_text_overlap = sorted(exposure_text & evaluation_text)
    report = {
        "exposure_rows": int(len(exposure)),
        "evaluation_rows": int(len(evaluation)),
        "exposure_question_ids": int(len(exposure_ids)),
        "evaluation_question_ids": int(len(evaluation_ids)),
        "question_id_overlap": sorted(exposure_ids & evaluation_ids),
        "exact_text_overlap_count": len(exact_text_overlap),
        "exact_text_overlap_examples": exact_text_overlap[:20],
    }
    if report["question_id_overlap"] or report["exact_text_overlap_count"]:
        raise ValueError(f"Evaluation leakage detected: {report}")
    return report


def remove_evaluation_text_duplicates(
    exposure: pd.DataFrame, evaluation: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """Remove whole exposure question groups whose text occurs in evaluation."""
    evaluation_text = {normalize_text(value) for value in evaluation["text"]}
    duplicate_ids = sorted(
        set(
            exposure.loc[
                exposure["text"].map(normalize_text).isin(evaluation_text),
                "question_id",
            ]
        )
    )
    filtered = exposure[~exposure["question_id"].isin(duplicate_ids)].copy()
    return filtered, duplicate_ids


def audit_partition_disjointness(partitions: dict[str, set[str]]) -> None:
    names = list(partitions)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            overlap = partitions[left_name] & partitions[right_name]
            if overlap:
                raise ValueError(f"Question IDs overlap between {left_name} and {right_name}: {sorted(overlap)[:5]}")
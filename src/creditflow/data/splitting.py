"""Stratified 70/15/15 splits with a locked holdout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from creditflow.data.errors import DataValidationError
from creditflow.jsonutil import to_jsonable
from creditflow.logging_utils import get_logger

logger = get_logger(__name__)


def _id_set(frame: pd.DataFrame, id_column: str) -> set[Any]:
    return set(frame[id_column].tolist())


def assert_split_integrity(
    source: pd.DataFrame,
    parts: dict[str, pd.DataFrame],
    id_column: str,
) -> None:
    sets = {name: _id_set(frame, id_column) for name, frame in parts.items()}
    names = list(sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = sets[left] & sets[right]
            if overlap:
                raise DataValidationError(
                    f"Split overlap between {left} and {right}: {len(overlap)} shared {id_column} values."
                )
    union: set[Any] = set()
    for ids in sets.values():
        union |= ids
    source_ids = _id_set(source, id_column)
    if union != source_ids:
        raise DataValidationError(
            "Split coverage failed: "
            f"source={len(source_ids)} union={len(union)} "
            f"missing={len(source_ids - union)} extra={len(union - source_ids)}."
        )


def split_labeled(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Split the labeled application table. The competition test file is not used.

    The application table has no application timestamp, so the configured
    stratified random split is used instead of a temporal split.
    """
    target = config["dataset"]["target_column"]
    id_column = config["dataset"]["id_column"]
    seed = int(config["split"]["seed"])
    train_fraction = float(config["split"]["train"])
    validation_fraction = float(config["split"]["validation"])
    test_fraction = float(config["split"]["test"])
    total = train_fraction + validation_fraction + test_fraction
    if abs(total - 1.0) > 1e-6:
        raise DataValidationError(f"Split fractions must sum to 1. They sum to {total}.")
    if frame[id_column].duplicated().any():
        raise DataValidationError(f"Cannot split while {id_column} still has duplicates.")
    if frame[target].nunique(dropna=False) < 2:
        raise DataValidationError("Stratified splitting needs both TARGET classes.")

    holdout_fraction = validation_fraction + test_fraction
    try:
        train, temp = train_test_split(
            frame,
            test_size=holdout_fraction,
            random_state=seed,
            stratify=frame[target],
        )
        relative_test = test_fraction / holdout_fraction
        validation, holdout = train_test_split(
            temp,
            test_size=relative_test,
            random_state=seed,
            stratify=temp[target],
        )
    except ValueError as exc:
        raise DataValidationError(f"Stratified split failed: {exc}") from exc

    parts = {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "holdout_test": holdout.reset_index(drop=True),
    }
    assert_split_integrity(frame, parts, id_column)
    logger.info(
        "Split rows train=%s validation=%s holdout_test=%s seed=%s",
        len(parts["train"]),
        len(parts["validation"]),
        len(parts["holdout_test"]),
        seed,
    )
    return parts


def write_split_artifacts(
    parts: dict[str, pd.DataFrame],
    directory: Path,
    *,
    id_column: str,
    seed: int,
) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for name, frame in parts.items():
        table_path = directory / f"{name}.csv"
        ids_path = directory / f"{name}_ids.csv"
        frame.to_csv(table_path, index=False)
        frame[[id_column]].to_csv(ids_path, index=False)
        written[name] = str(table_path)
        written[f"{name}_ids"] = str(ids_path)

    holdout_ids = sorted(int(value) for value in parts["holdout_test"][id_column].tolist())
    digest = hashlib.sha256("\n".join(str(value) for value in holdout_ids).encode("utf-8")).hexdigest()
    lock = {
        "id_column": id_column,
        "seed": seed,
        "n_ids": len(holdout_ids),
        "sha256": digest,
        "locked": True,
        "note": (
            "Held-out ids from application_train.csv. "
            "Do not use them for training or model selection. "
            "This is not the unlabeled Kaggle competition test file."
        ),
    }
    lock_path = directory / "test_lock.json"
    lock_path.write_text(json.dumps(to_jsonable(lock), indent=2) + "\n", encoding="utf-8")
    written["test_lock"] = str(lock_path)
    return written

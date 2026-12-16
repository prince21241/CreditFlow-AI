"""Load Home Credit application tables from configurable paths."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from creditflow.data.errors import DataAccessError, DataValidationError
from creditflow.logging_utils import get_logger

logger = get_logger(__name__)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, description: str) -> None:
    if path.is_file():
        return
    raise DataAccessError(
        f"Missing {description}: {path}. "
        "Download application_train.csv and application_test.csv from "
        "https://www.kaggle.com/competitions/home-credit-default-risk/data "
        "and place them in data/raw/. No dataset was fabricated."
    )


def load_csv(path: Path, *, description: str) -> pd.DataFrame:
    """Load a CSV or raise an actionable error for a missing or malformed file."""
    require_file(path, description)
    try:
        frame = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError) as exc:
        raise DataAccessError(f"Could not read {description} at {path}: {exc}") from exc
    if frame.empty and len(frame.columns) == 0:
        raise DataAccessError(f"{description} at {path} has no columns.")
    logger.info("Loaded %s rows=%s columns=%s path=%s", description, len(frame), frame.shape[1], path)
    return frame


def require_columns(frame: pd.DataFrame, columns: list[str], *, description: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise DataValidationError(
            f"{description} is missing required columns: {', '.join(missing)}."
        )


def duplicate_id_count(frame: pd.DataFrame, id_column: str) -> int:
    if id_column not in frame.columns:
        return 0
    return int(frame[id_column].duplicated().sum())


def dataset_metadata(path: Path, frame: pd.DataFrame, *, id_column: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "duplicate_ids": duplicate_id_count(frame, id_column),
        "columns": [str(column) for column in frame.columns],
    }

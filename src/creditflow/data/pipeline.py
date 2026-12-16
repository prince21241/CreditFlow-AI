"""Command-line data pipeline for phase 1."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from creditflow.config import configured_path, load_config
from creditflow.data.eda import run_eda
from creditflow.data.errors import DataValidationError
from creditflow.data.features import add_financial_features, default_predictive_features
from creditflow.data.ingestion import dataset_metadata, load_csv, require_columns
from creditflow.data.preprocessing import clean_applications
from creditflow.data.splitting import split_labeled, write_split_artifacts
from creditflow.data.validation import (
    processed_schema,
    raise_if_invalid,
    raw_schema,
    validate_frame,
    write_quality_report,
)
from creditflow.jsonutil import to_jsonable
from creditflow.logging_utils import get_logger

logger = get_logger(__name__)


def run_pipeline(config_path: str | Path) -> dict[str, Any]:
    """Ingest, validate, clean, featurize, split, and write artifacts.

    Exits with DataAccessError when the Home Credit files are absent.
    Does not fit imputers, encoders, or scalers.
    """
    config = load_config(config_path)
    dataset = config["dataset"]
    id_column = dataset["id_column"]
    target_column = dataset["target_column"]
    raw_dir = configured_path(config, "paths", "raw_dir")
    interim_dir = configured_path(config, "paths", "interim_dir")
    processed_dir = configured_path(config, "paths", "processed_dir")
    figures_dir = configured_path(config, "paths", "figures_dir")
    quality_dir = configured_path(config, "paths", "quality_dir")
    train_path = raw_dir / dataset["train_file"]
    competition_test_path = raw_dir / dataset["test_file"]

    train_raw = load_csv(train_path, description="labeled application_train.csv")
    require_columns(train_raw, list(config["required_columns"]["labeled"]), description="application_train.csv")
    competition_test = load_csv(competition_test_path, description="unlabeled application_test.csv")
    require_columns(
        competition_test,
        list(config["required_columns"]["unlabeled"]),
        description="application_test.csv",
    )
    if target_column in competition_test.columns:
        raise DataValidationError(
            f"{dataset['test_file']} contains {target_column}. "
            "The competition test file must stay unlabeled and is not an evaluation set."
        )

    raw_result = validate_frame(
        train_raw,
        raw_schema(labeled=True, id_column=id_column, target_column=target_column),
        stage="raw_labeled",
        id_column=id_column,
        target_column=target_column,
    )
    write_quality_report(
        quality_dir / "raw_labeled_quality.json",
        raw_result,
        extra={"source": str(train_path), "real_home_credit_file": True},
    )
    raise_if_invalid(raw_result)

    unlabeled_result = validate_frame(
        competition_test,
        raw_schema(labeled=False, id_column=id_column, target_column=target_column),
        stage="raw_unlabeled_competition_test",
        id_column=id_column,
        target_column=target_column,
    )
    write_quality_report(
        quality_dir / "competition_test_quality.json",
        unlabeled_result,
        extra={
            "source": str(competition_test_path),
            "used_as_labeled_evaluation": False,
        },
    )
    raise_if_invalid(unlabeled_result)

    cleaned, cleaning_notes = clean_applications(train_raw, config)
    featured = add_financial_features(cleaned)
    interim_dir.mkdir(parents=True, exist_ok=True)
    interim_path = interim_dir / "application_train_cleaned.csv"
    featured.to_csv(interim_path, index=False)

    processed_result = validate_frame(
        featured,
        processed_schema(id_column=id_column, target_column=target_column),
        stage="processed_labeled",
        id_column=id_column,
        target_column=target_column,
    )
    processed_result.warnings.extend(cleaning_notes)
    write_quality_report(
        quality_dir / "processed_labeled_quality.json",
        processed_result,
        extra={"cleaning_notes": cleaning_notes, "preprocessing_fitted": False},
    )
    raise_if_invalid(processed_result)

    parts = split_labeled(featured, config)
    written = write_split_artifacts(
        parts,
        processed_dir,
        id_column=id_column,
        seed=int(config["split"]["seed"]),
    )
    eda_summary = run_eda(
        featured,
        figures_dir,
        id_column=id_column,
        target_column=target_column,
        protected_columns=list(config["features"]["protected_columns"]),
    )
    predictors = default_predictive_features(list(featured.columns), config)
    metadata = {
        "dataset_name": dataset["name"],
        "source_url": dataset["source_url"],
        "config_path": str(config["_config_path"]),
        "seed": int(config["split"]["seed"]),
        "split": {
            "train": config["split"]["train"],
            "validation": config["split"]["validation"],
            "test": config["split"]["test"],
        },
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "preprocessing_fitted": False,
        "real_data": True,
        "train_file": dataset_metadata(train_path, train_raw, id_column=id_column),
        "competition_test_file": dataset_metadata(
            competition_test_path,
            competition_test,
            id_column=id_column,
        ),
        "competition_test_used_as_labeled_evaluation": False,
        "split_sizes": {name: int(len(frame)) for name, frame in parts.items()},
        "default_predictive_features": predictors,
        "protected_columns_retained_for_fairness": list(config["features"]["protected_columns"]),
        "cleaning_notes": cleaning_notes,
        "eda": eda_summary,
        "artifacts": written,
        "interim_table": str(interim_path),
    }
    metadata_path = processed_dir / "pipeline_metadata.json"
    metadata_path.write_text(json.dumps(to_jsonable(metadata), indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote pipeline metadata to %s", metadata_path)
    return metadata

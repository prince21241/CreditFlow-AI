"""Pandera checks and machine-readable data-quality reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from creditflow.data.errors import DataValidationError
from creditflow.jsonutil import to_jsonable

LABELED_NUMERIC = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_FAM_MEMBERS",
)

ENGINEERED_COLUMNS = (
    "AGE_YEARS",
    "EMPLOYMENT_DURATION_YEARS",
    "CREDIT_TO_INCOME",
    "ANNUITY_TO_INCOME",
    "CREDIT_TO_GOODS_PRICE",
    "CREDIT_TO_ANNUITY",
    "INCOME_PER_HOUSEHOLD_MEMBER",
    "EMPLOYMENT_TO_AGE",
)


@dataclass
class ValidationResult:
    ok: bool
    stage: str
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0
    n_columns: int = 0
    duplicate_ids: int = 0
    missing: dict[str, dict[str, float | int]] = field(default_factory=dict)
    class_distribution: dict[str, int] | None = None


def _non_negative(column: str) -> dict[str, pa.Column]:
    return {
        column: pa.Column(
            float,
            checks=pa.Check.ge(0),
            nullable=True,
            coerce=True,
            required=False,
        )
    }


def raw_schema(*, labeled: bool, id_column: str, target_column: str) -> pa.DataFrameSchema:
    columns: dict[str, pa.Column] = {
        id_column: pa.Column(int, nullable=False, coerce=True),
    }
    if labeled:
        columns[target_column] = pa.Column(
            int,
            checks=pa.Check.isin([0, 1]),
            nullable=False,
            coerce=True,
        )
    for name in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CNT_FAM_MEMBERS"):
        columns.update(_non_negative(name))
    columns["DAYS_BIRTH"] = pa.Column(float, nullable=True, coerce=True, required=False)
    columns["DAYS_EMPLOYED"] = pa.Column(float, nullable=True, coerce=True, required=False)
    return pa.DataFrameSchema(columns, strict=False, coerce=False)


def processed_schema(*, id_column: str, target_column: str) -> pa.DataFrameSchema:
    columns: dict[str, pa.Column] = {
        id_column: pa.Column(int, nullable=False, unique=True, coerce=True),
        target_column: pa.Column(
            int,
            checks=pa.Check.isin([0, 1]),
            nullable=False,
            coerce=True,
        ),
    }
    for name in ENGINEERED_COLUMNS:
        columns[name] = pa.Column(float, nullable=True, coerce=True, required=False)
    return pa.DataFrameSchema(columns, strict=False, coerce=False)


def _schema_failures(exc: SchemaErrors) -> list[str]:
    failure_cases = getattr(exc, "failure_cases", None)
    if isinstance(failure_cases, pd.DataFrame) and not failure_cases.empty:
        preview = failure_cases.head(10).to_dict(orient="records")
        return [json.dumps(to_jsonable(row)) for row in preview]
    message = str(exc).strip()
    return [message[:500] or "Schema validation failed."]


def missing_statistics(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    total = len(frame)
    stats: dict[str, dict[str, float | int]] = {}
    for column in frame.columns:
        count = int(frame[column].isna().sum())
        fraction = float(count / total) if total else 0.0
        stats[str(column)] = {"count": count, "fraction": fraction}
    return stats


def class_distribution(frame: pd.DataFrame, target_column: str) -> dict[str, int] | None:
    if target_column not in frame.columns:
        return None
    counts = frame[target_column].value_counts(dropna=False).to_dict()
    return {str(key): int(value) for key, value in counts.items()}


def validate_frame(
    frame: pd.DataFrame,
    schema: pa.DataFrameSchema,
    *,
    stage: str,
    id_column: str,
    target_column: str,
) -> ValidationResult:
    failures: list[str] = []
    warnings: list[str] = []
    try:
        schema.validate(frame, lazy=True)
    except SchemaErrors as exc:
        failures.extend(_schema_failures(exc))

    duplicate_ids = 0
    if id_column in frame.columns:
        duplicate_ids = int(frame[id_column].duplicated().sum())
        if stage == "processed" and duplicate_ids:
            failures.append(f"{duplicate_ids} duplicate {id_column} values remain after cleaning.")

    numeric = frame.select_dtypes(include="number")
    if not numeric.empty and bool(numeric.isin([float("inf"), float("-inf")]).any().any()):
        failures.append("Infinite numeric values are present.")

    missing = missing_statistics(frame)
    high_missing = [
        column for column, info in missing.items() if float(info["fraction"]) >= 0.5 and info["count"]
    ]
    if high_missing:
        warnings.append(
            "At least half of the values are missing in: " + ", ".join(sorted(high_missing)[:15])
        )

    return ValidationResult(
        ok=not failures,
        stage=stage,
        failures=failures,
        warnings=warnings,
        n_rows=int(len(frame)),
        n_columns=int(frame.shape[1]),
        duplicate_ids=duplicate_ids,
        missing=missing,
        class_distribution=class_distribution(frame, target_column),
    )


def raise_if_invalid(result: ValidationResult) -> None:
    if result.ok:
        return
    raise DataValidationError(
        f"{result.stage} validation failed: " + "; ".join(result.failures[:5])
    )


def write_quality_report(path: Path, result: ValidationResult, extra: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(result)
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n", encoding="utf-8")

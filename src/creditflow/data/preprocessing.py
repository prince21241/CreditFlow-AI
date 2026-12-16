"""Deterministic cleaning. Learned imputers and scalers are not fitted here."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from creditflow.logging_utils import get_logger

logger = get_logger(__name__)

NUMERIC_CANDIDATES = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
)


def clean_applications(frame: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Clean without imputation or outlier deletion.

    Missing values stay missing so that Phase 2 can fit imputers on the
    training split only. Sentinel employment days and unknown gender codes
    are mapped to missing because they are documented non-measurements.
    """
    notes: list[str] = []
    cleaned = frame.copy()
    id_column = config["dataset"]["id_column"]
    sentinel = config["sentinels"]["days_employed"]
    unknown_gender = str(config["sentinels"]["gender_unknown"])

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    dropped_exact = before - len(cleaned)
    if dropped_exact:
        notes.append(f"Dropped {dropped_exact} exact duplicate rows.")

    if id_column in cleaned.columns:
        repeated = int(cleaned[id_column].duplicated(keep="first").sum())
        if repeated:
            cleaned = cleaned.loc[~cleaned[id_column].duplicated(keep="first")].copy()
            notes.append(
                f"Dropped {repeated} extra rows that reused {id_column}. "
                "The first row is kept. This is identifier hygiene, not imputation."
            )

    for column in NUMERIC_CANDIDATES:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    numeric = cleaned.select_dtypes(include="number")
    if not numeric.empty:
        infinite = ~np.isfinite(numeric.to_numpy(dtype=float))
        n_infinite = int(np.isinf(numeric.to_numpy(dtype=float)).sum())
        if n_infinite:
            cleaned[numeric.columns] = numeric.mask(infinite)
            notes.append(f"Replaced {n_infinite} infinite numeric values with missing.")

    if "DAYS_EMPLOYED" in cleaned.columns:
        employed = cleaned["DAYS_EMPLOYED"]
        sentinel_mask = employed == sentinel
        n_sentinel = int(sentinel_mask.sum())
        if n_sentinel:
            cleaned.loc[sentinel_mask, "DAYS_EMPLOYED"] = np.nan
            notes.append(
                f"Replaced {n_sentinel} DAYS_EMPLOYED values of {sentinel} with missing. "
                "Public descriptions of this table use that value as a non-employment sentinel."
            )
        positive = cleaned["DAYS_EMPLOYED"].dropna() > 0
        n_positive = int(positive.sum())
        if n_positive:
            cleaned.loc[cleaned["DAYS_EMPLOYED"] > 0, "DAYS_EMPLOYED"] = np.nan
            notes.append(
                f"Replaced {n_positive} positive DAYS_EMPLOYED values with missing. "
                "Employment days are recorded relative to the application and should not be positive."
            )

    if "CODE_GENDER" in cleaned.columns:
        unknown = cleaned["CODE_GENDER"].astype("string") == unknown_gender
        n_unknown = int(unknown.sum())
        if n_unknown:
            cleaned.loc[unknown, "CODE_GENDER"] = pd.NA
            notes.append(
                f"Replaced {n_unknown} CODE_GENDER values of {unknown_gender} with missing."
            )

    notes.append(
        "Missing values were not imputed and outliers were not deleted. "
        "Those learned steps are reserved for Phase 2 and must be fit on the training split only."
    )
    logger.info("Cleaned applications rows=%s notes=%s", len(cleaned), len(notes))
    return cleaned.reset_index(drop=True), notes


def build_unfitted_phase2_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Return a sklearn preprocessor that Phase 1 must not fit."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, numeric_columns),
            ("categorical", categorical, categorical_columns),
        ]
    )

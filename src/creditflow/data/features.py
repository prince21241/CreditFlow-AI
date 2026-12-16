"""Financial features computed only from columns present on the application table."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25

FEATURE_FORMULAS: dict[str, str] = {
    "AGE_YEARS": "(-DAYS_BIRTH) / 365.25",
    "EMPLOYMENT_DURATION_YEARS": "(-DAYS_EMPLOYED) / 365.25 after sentinel days are missing",
    "CREDIT_TO_INCOME": "AMT_CREDIT / AMT_INCOME_TOTAL",
    "ANNUITY_TO_INCOME": "AMT_ANNUITY / AMT_INCOME_TOTAL",
    "CREDIT_TO_GOODS_PRICE": "AMT_CREDIT / AMT_GOODS_PRICE",
    "CREDIT_TO_ANNUITY": "AMT_CREDIT / AMT_ANNUITY",
    "INCOME_PER_HOUSEHOLD_MEMBER": "AMT_INCOME_TOTAL / CNT_FAM_MEMBERS",
    "EMPLOYMENT_TO_AGE": "EMPLOYMENT_DURATION_YEARS / AGE_YEARS",
}


def safe_ratio(numerator: pd.Series | float, denominator: pd.Series | float) -> pd.Series:
    """Divide and return missing when the denominator is zero, missing, or non-finite."""
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    if np.isscalar(num):
        num = pd.Series(num, index=getattr(den, "index", None))
    if np.isscalar(den):
        den = pd.Series(float(den), index=num.index)
    result = num.astype(float) / den.astype(float)
    invalid = num.isna() | den.isna() | den.eq(0) | ~np.isfinite(num.to_numpy()) | ~np.isfinite(den.to_numpy())
    result = result.mask(invalid)
    result = result.mask(~np.isfinite(result.to_numpy()))
    return result


def add_financial_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add ratios. Missing inputs stay missing. Zero denominators stay missing, not infinite."""
    out = frame.copy()
    if "DAYS_BIRTH" in out.columns:
        out["AGE_YEARS"] = safe_ratio(-pd.to_numeric(out["DAYS_BIRTH"], errors="coerce"), DAYS_PER_YEAR)
    if "DAYS_EMPLOYED" in out.columns:
        employed = pd.to_numeric(out["DAYS_EMPLOYED"], errors="coerce")
        out["EMPLOYMENT_DURATION_YEARS"] = safe_ratio(-employed, DAYS_PER_YEAR)
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= set(out.columns):
        out["CREDIT_TO_INCOME"] = safe_ratio(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(out.columns):
        out["ANNUITY_TO_INCOME"] = safe_ratio(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    if {"AMT_CREDIT", "AMT_GOODS_PRICE"} <= set(out.columns):
        out["CREDIT_TO_GOODS_PRICE"] = safe_ratio(out["AMT_CREDIT"], out["AMT_GOODS_PRICE"])
    if {"AMT_CREDIT", "AMT_ANNUITY"} <= set(out.columns):
        out["CREDIT_TO_ANNUITY"] = safe_ratio(out["AMT_CREDIT"], out["AMT_ANNUITY"])
    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"} <= set(out.columns):
        out["INCOME_PER_HOUSEHOLD_MEMBER"] = safe_ratio(out["AMT_INCOME_TOTAL"], out["CNT_FAM_MEMBERS"])
    if {"EMPLOYMENT_DURATION_YEARS", "AGE_YEARS"} <= set(out.columns):
        out["EMPLOYMENT_TO_AGE"] = safe_ratio(
            out["EMPLOYMENT_DURATION_YEARS"],
            out["AGE_YEARS"],
        )
    return out


def default_predictive_features(columns: list[str], config: dict[str, Any]) -> list[str]:
    """Columns allowed in a future default model.

    Identifiers, the label, protected attributes, and external scores are omitted.
    Protected columns remain on the saved tables for a later fairness check.
    """
    excluded = set(config["features"]["excluded_from_predictors"])
    excluded.update(config["features"]["protected_columns"])
    return [column for column in columns if column not in excluded]

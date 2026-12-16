"""Financial feature math, zero denominators, and leakage exclusions."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from creditflow.config import load_config
from creditflow.data.features import (
    FEATURE_FORMULAS,
    add_financial_features,
    default_predictive_features,
    safe_ratio,
)
from tests.data.conftest import ROOT, make_applications


def test_safe_ratio_handles_zero_and_missing():
    numerator = pd.Series([10.0, 10.0, 10.0, np.nan])
    denominator = pd.Series([2.0, 0.0, np.nan, 4.0])
    result = safe_ratio(numerator, denominator)
    assert result.iloc[0] == 5.0
    assert result.iloc[1:].isna().all()
    assert np.isfinite(result.dropna()).all()


def test_feature_formulas_match_known_inputs():
    frame = pd.DataFrame(
        {
            "DAYS_BIRTH": [-3652.5],
            "DAYS_EMPLOYED": [-365.25],
            "AMT_CREDIT": [100.0],
            "AMT_INCOME_TOTAL": [50.0],
            "AMT_ANNUITY": [10.0],
            "AMT_GOODS_PRICE": [80.0],
            "CNT_FAM_MEMBERS": [2.0],
        }
    )
    featured = add_financial_features(frame)
    assert featured.loc[0, "AGE_YEARS"] == 10
    assert featured.loc[0, "EMPLOYMENT_DURATION_YEARS"] == 1
    assert featured.loc[0, "CREDIT_TO_INCOME"] == 2
    assert featured.loc[0, "ANNUITY_TO_INCOME"] == 0.2
    assert featured.loc[0, "CREDIT_TO_GOODS_PRICE"] == 1.25
    assert featured.loc[0, "CREDIT_TO_ANNUITY"] == 10
    assert featured.loc[0, "INCOME_PER_HOUSEHOLD_MEMBER"] == 25
    assert featured.loc[0, "EMPLOYMENT_TO_AGE"] == 0.1
    assert "debt_to_income" not in featured.columns
    assert set(FEATURE_FORMULAS) <= set(featured.columns)


def test_zero_income_does_not_create_infinite_credit_ratio():
    frame = make_applications(4)
    frame.loc[0, "AMT_INCOME_TOTAL"] = 0
    frame.loc[1, "AMT_ANNUITY"] = 0
    frame.loc[2, "CNT_FAM_MEMBERS"] = 0
    featured = add_financial_features(frame)
    assert pd.isna(featured.loc[0, "CREDIT_TO_INCOME"])
    assert pd.isna(featured.loc[1, "CREDIT_TO_ANNUITY"])
    assert pd.isna(featured.loc[2, "INCOME_PER_HOUSEHOLD_MEMBER"])
    numeric = featured[list(FEATURE_FORMULAS)].to_numpy(dtype=float)
    assert not np.isinf(numeric).any()


def test_default_predictors_exclude_protected_attributes_ids_and_external_scores():
    config = load_config(ROOT / "configs" / "data_config.yaml")
    featured = add_financial_features(make_applications(5))
    predictors = default_predictive_features(list(featured.columns), config)
    forbidden = {
        "SK_ID_CURR",
        "TARGET",
        "CODE_GENDER",
        "NAME_FAMILY_STATUS",
        "NAME_EDUCATION_TYPE",
        "OCCUPATION_TYPE",
        "ORGANIZATION_TYPE",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    }
    assert forbidden.isdisjoint(predictors)
    assert "CREDIT_TO_INCOME" in predictors
    assert "CODE_GENDER" in featured.columns


def test_phase1_sources_do_not_call_fit():
    root = ROOT / "src" / "creditflow"
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"fit", "fit_transform"}, path

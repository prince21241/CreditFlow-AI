"""Schema validation, sentinels, and cleaning behavior."""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditflow.config import load_config
from creditflow.data.preprocessing import build_unfitted_phase2_preprocessor, clean_applications
from creditflow.data.validation import processed_schema, raw_schema, validate_frame
from tests.data.conftest import ROOT, make_applications


def test_raw_schema_accepts_a_labeled_fixture():
    frame = make_applications(30)
    result = validate_frame(
        frame,
        raw_schema(labeled=True, id_column="SK_ID_CURR", target_column="TARGET"),
        stage="raw_labeled",
        id_column="SK_ID_CURR",
        target_column="TARGET",
    )
    assert result.ok
    assert result.class_distribution is not None
    assert result.n_rows == 30


def test_invalid_target_fails_schema():
    frame = make_applications(10)
    frame.loc[0, "TARGET"] = 5
    result = validate_frame(
        frame,
        raw_schema(labeled=True, id_column="SK_ID_CURR", target_column="TARGET"),
        stage="raw_labeled",
        id_column="SK_ID_CURR",
        target_column="TARGET",
    )
    assert not result.ok
    assert result.failures


def test_negative_income_fails_schema():
    frame = make_applications(10)
    frame.loc[0, "AMT_INCOME_TOTAL"] = -10
    result = validate_frame(
        frame,
        raw_schema(labeled=True, id_column="SK_ID_CURR", target_column="TARGET"),
        stage="raw_labeled",
        id_column="SK_ID_CURR",
        target_column="TARGET",
    )
    assert not result.ok


def test_sentinel_employment_and_unknown_gender_become_missing():
    config = load_config(ROOT / "configs" / "data_config.yaml")
    frame = make_applications(12)
    frame.loc[0, "DAYS_EMPLOYED"] = 365243
    frame.loc[1, "CODE_GENDER"] = "XNA"
    frame.loc[2, "AMT_CREDIT"] = np.inf
    cleaned, notes = clean_applications(frame, config)
    assert pd.isna(cleaned.loc[0, "DAYS_EMPLOYED"])
    assert pd.isna(cleaned.loc[1, "CODE_GENDER"])
    assert pd.isna(cleaned.loc[2, "AMT_CREDIT"])
    assert any("365243" in note for note in notes)
    assert any("not imputed" in note for note in notes)
    assert len(cleaned) == len(frame)


def test_duplicate_ids_keep_the_first_row():
    config = load_config(ROOT / "configs" / "data_config.yaml")
    frame = make_applications(8)
    frame.loc[3, "SK_ID_CURR"] = frame.loc[1, "SK_ID_CURR"]
    frame.loc[3, "AMT_INCOME_TOTAL"] = 123.0
    cleaned, notes = clean_applications(frame, config)
    assert cleaned["SK_ID_CURR"].is_unique
    kept = cleaned.loc[cleaned["SK_ID_CURR"] == frame.loc[1, "SK_ID_CURR"], "AMT_INCOME_TOTAL"]
    assert kept.iloc[0] == frame.loc[1, "AMT_INCOME_TOTAL"]
    assert any("first" in note for note in notes)


def test_processed_schema_rejects_duplicate_ids():
    frame = make_applications(6)
    frame.loc[1, "SK_ID_CURR"] = frame.loc[0, "SK_ID_CURR"]
    result = validate_frame(
        frame,
        processed_schema(id_column="SK_ID_CURR", target_column="TARGET"),
        stage="processed",
        id_column="SK_ID_CURR",
        target_column="TARGET",
    )
    assert not result.ok


def test_phase2_preprocessor_is_not_fitted():
    preprocessor = build_unfitted_phase2_preprocessor(["AMT_INCOME_TOTAL"], ["NAME_INCOME_TYPE"])
    assert not hasattr(preprocessor, "transformers_")

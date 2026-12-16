"""Ingestion checks, including missing files and malformed CSVs."""

from __future__ import annotations

import pandas as pd
import pytest

from creditflow.data.errors import DataAccessError, DataValidationError
from creditflow.data.ingestion import duplicate_id_count, file_sha256, load_csv, require_columns
from tests.data.conftest import make_applications


def test_load_csv_records_shape_and_checksum(tmp_path):
    frame = make_applications(20)
    path = tmp_path / "application_train.csv"
    frame.to_csv(path, index=False)
    loaded = load_csv(path, description="fixture")
    assert len(loaded) == 20
    assert file_sha256(path) == file_sha256(path)
    assert len(file_sha256(path)) == 64


def test_missing_file_is_an_access_error(tmp_path):
    with pytest.raises(DataAccessError, match="Missing"):
        load_csv(tmp_path / "application_train.csv", description="labeled application_train.csv")


def test_malformed_csv_is_an_access_error(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text('SK_ID_CURR,TARGET\n"unterminated\n', encoding="utf-8")
    with pytest.raises(DataAccessError, match="Could not read"):
        load_csv(path, description="broken fixture")


def test_missing_required_column():
    frame = make_applications(5).drop(columns=["AMT_CREDIT"])
    with pytest.raises(DataValidationError, match="AMT_CREDIT"):
        require_columns(frame, ["SK_ID_CURR", "TARGET", "AMT_CREDIT"], description="fixture")


def test_duplicate_identifiers_are_counted():
    frame = make_applications(5)
    frame.loc[1, "SK_ID_CURR"] = frame.loc[0, "SK_ID_CURR"]
    assert duplicate_id_count(frame, "SK_ID_CURR") == 1


def test_empty_file_is_an_access_error(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DataAccessError):
        load_csv(path, description="empty fixture")


def test_load_csv_does_not_require_pandas_na_token_invention(tmp_path):
    frame = pd.DataFrame({"SK_ID_CURR": [1], "TARGET": [0], "AMT_INCOME_TOTAL": [None]})
    path = tmp_path / "na.csv"
    frame.to_csv(path, index=False)
    loaded = load_csv(path, description="fixture")
    assert loaded["AMT_INCOME_TOTAL"].isna().all()

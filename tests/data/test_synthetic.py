"""Synthetic applicants stay unlabeled and reproducible."""

from __future__ import annotations

import pandas as pd

from creditflow.data.synthetic import EDGE_CASES, generate_applicants


def test_default_generation_is_reproducible_and_unlabeled():
    first = generate_applicants(1000, 42)
    second = generate_applicants(1000, 42)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 1000
    assert set(first["record_type"]) == {"synthetic"}
    forbidden = {"TARGET", "default_label", "optimal_credit_limit", "SK_ID_CURR"}
    assert forbidden.isdisjoint(first.columns)
    assert first["edge_case"].iloc[0] == EDGE_CASES[0]["edge_case"]
    assert (first["edge_case"] != "").sum() == len(EDGE_CASES)


def test_seed_changes_random_rows_but_not_named_edge_cases():
    left = generate_applicants(1000, 1)
    right = generate_applicants(1000, 2)
    assert left.loc[0, "annual_income"] == right.loc[0, "annual_income"]
    assert left.loc[len(EDGE_CASES), "annual_income"] != right.loc[len(EDGE_CASES), "annual_income"]


def test_edge_cases_include_zero_income_and_utilization_above_one():
    frame = generate_applicants(1000, 42)
    by_name = frame.set_index("edge_case")
    assert by_name.loc["zero_income", "annual_income"] == 0
    assert by_name.loc["zero_debt", "monthly_debt"] == 0
    assert by_name.loc["utilization_above_one", "credit_utilization"] > 1
    assert pd.isna(by_name.loc["missing_income", "annual_income"])
    assert by_name.loc["negative_requested_limit", "requested_credit_limit"] < 0

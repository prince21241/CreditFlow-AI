"""Synthetic applicants for later underwriting tests. Not training data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

EDGE_CASES: list[dict[str, Any]] = [
    {
        "edge_case": "high_income_low_score",
        "annual_income": 250000.0,
        "credit_score": 520,
        "monthly_debt": 800.0,
        "monthly_expenses": 3000.0,
        "employment_years": 12.0,
        "credit_utilization": 0.15,
        "payment_history": "current",
        "requested_credit_limit": 20000.0,
    },
    {
        "edge_case": "low_income_high_score",
        "annual_income": 28000.0,
        "credit_score": 810,
        "monthly_debt": 150.0,
        "monthly_expenses": 1600.0,
        "employment_years": 8.0,
        "credit_utilization": 0.05,
        "payment_history": "current",
        "requested_credit_limit": 5000.0,
    },
    {
        "edge_case": "high_debt",
        "annual_income": 60000.0,
        "credit_score": 640,
        "monthly_debt": 4500.0,
        "monthly_expenses": 2200.0,
        "employment_years": 4.0,
        "credit_utilization": 0.72,
        "payment_history": "30_days_late",
        "requested_credit_limit": 15000.0,
    },
    {
        "edge_case": "zero_debt",
        "annual_income": 72000.0,
        "credit_score": 740,
        "monthly_debt": 0.0,
        "monthly_expenses": 2400.0,
        "employment_years": 6.0,
        "credit_utilization": 0.0,
        "payment_history": "current",
        "requested_credit_limit": 8000.0,
    },
    {
        "edge_case": "high_utilization",
        "annual_income": 54000.0,
        "credit_score": 610,
        "monthly_debt": 900.0,
        "monthly_expenses": 2000.0,
        "employment_years": 3.0,
        "credit_utilization": 0.97,
        "payment_history": "30_days_late",
        "requested_credit_limit": 12000.0,
    },
    {
        "edge_case": "excessive_requested_credit",
        "annual_income": 48000.0,
        "credit_score": 670,
        "monthly_debt": 400.0,
        "monthly_expenses": 1800.0,
        "employment_years": 5.0,
        "credit_utilization": 0.22,
        "payment_history": "current",
        "requested_credit_limit": 500000.0,
    },
    {
        "edge_case": "zero_income",
        "annual_income": 0.0,
        "credit_score": 600,
        "monthly_debt": 200.0,
        "monthly_expenses": 900.0,
        "employment_years": 1.0,
        "credit_utilization": 0.4,
        "payment_history": "missing",
        "requested_credit_limit": 3000.0,
    },
    {
        "edge_case": "missing_income",
        "annual_income": np.nan,
        "credit_score": 690,
        "monthly_debt": 300.0,
        "monthly_expenses": 1500.0,
        "employment_years": 7.0,
        "credit_utilization": 0.18,
        "payment_history": "current",
        "requested_credit_limit": 6000.0,
    },
    {
        "edge_case": "utilization_above_one",
        "annual_income": 51000.0,
        "credit_score": 580,
        "monthly_debt": 1100.0,
        "monthly_expenses": 1900.0,
        "employment_years": 2.0,
        "credit_utilization": 1.35,
        "payment_history": "60_days_late",
        "requested_credit_limit": 9000.0,
    },
    {
        "edge_case": "negative_requested_limit",
        "annual_income": 64000.0,
        "credit_score": 700,
        "monthly_debt": 250.0,
        "monthly_expenses": 2100.0,
        "employment_years": 9.0,
        "credit_utilization": 0.1,
        "payment_history": "current",
        "requested_credit_limit": -500.0,
    },
    {
        "edge_case": "zero_requested_limit",
        "annual_income": 58000.0,
        "credit_score": 710,
        "monthly_debt": 220.0,
        "monthly_expenses": 1700.0,
        "employment_years": 4.5,
        "credit_utilization": 0.12,
        "payment_history": "current",
        "requested_credit_limit": 0.0,
    },
    {
        "edge_case": "missing_credit_score",
        "annual_income": 77000.0,
        "credit_score": np.nan,
        "monthly_debt": 500.0,
        "monthly_expenses": 2500.0,
        "employment_years": 10.0,
        "credit_utilization": 0.2,
        "payment_history": "current",
        "requested_credit_limit": 10000.0,
    },
    {
        "edge_case": "missing_employment",
        "annual_income": 43000.0,
        "credit_score": 650,
        "monthly_debt": 350.0,
        "monthly_expenses": 1600.0,
        "employment_years": np.nan,
        "credit_utilization": 0.33,
        "payment_history": "missing",
        "requested_credit_limit": 4000.0,
    },
    {
        "edge_case": "negative_employment",
        "annual_income": 39000.0,
        "credit_score": 630,
        "monthly_debt": 280.0,
        "monthly_expenses": 1400.0,
        "employment_years": -2.0,
        "credit_utilization": 0.25,
        "payment_history": "30_days_late",
        "requested_credit_limit": 3500.0,
    },
    {
        "edge_case": "high_debt_and_utilization",
        "annual_income": 45000.0,
        "credit_score": 560,
        "monthly_debt": 3200.0,
        "monthly_expenses": 1800.0,
        "employment_years": 1.5,
        "credit_utilization": 1.1,
        "payment_history": "60_days_late",
        "requested_credit_limit": 25000.0,
    },
    {
        "edge_case": "invalid_payment_history",
        "annual_income": 66000.0,
        "credit_score": 680,
        "monthly_debt": 410.0,
        "monthly_expenses": 2000.0,
        "employment_years": 6.5,
        "credit_utilization": 0.28,
        "payment_history": "not_a_status",
        "requested_credit_limit": 7000.0,
    },
]


def generate_applicants(n_applicants: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Build fictional applicants. There is no default label and no recommended limit.

    The first rows are the named edge cases. The rest are seeded draws.
    ``n_applicants`` must be at least as large as the edge-case list when those
    cases should be included; smaller values keep a prefix of the edge cases
    and add no random rows.
    """
    if n_applicants < 1:
        raise ValueError("n_applicants must be at least 1.")
    generator = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for case in EDGE_CASES[:n_applicants]:
        rows.append(dict(case))

    remaining = n_applicants - len(rows)
    incomes = generator.lognormal(mean=10.8, sigma=0.35, size=remaining)
    scores = generator.integers(500, 820, size=remaining)
    debts = generator.uniform(0, 1500, size=remaining)
    expenses = generator.uniform(800, 4000, size=remaining)
    employment = generator.uniform(0, 25, size=remaining)
    utilization = generator.uniform(0, 0.9, size=remaining)
    limits = generator.uniform(1000, 30000, size=remaining)
    histories = generator.choice(["current", "30_days_late", "60_days_late"], size=remaining)
    for index in range(remaining):
        rows.append(
            {
                "edge_case": "",
                "annual_income": float(incomes[index]),
                "credit_score": int(scores[index]),
                "monthly_debt": float(debts[index]),
                "monthly_expenses": float(expenses[index]),
                "employment_years": float(employment[index]),
                "credit_utilization": float(utilization[index]),
                "payment_history": str(histories[index]),
                "requested_credit_limit": float(limits[index]),
            }
        )

    frame = pd.DataFrame(rows)
    frame.insert(0, "applicant_id", [f"SYN-{index:06d}" for index in range(len(frame))])
    frame.insert(1, "record_type", "synthetic")
    frame.insert(2, "source", "synthetic_generator")
    forbidden = {"TARGET", "default_label", "optimal_credit_limit", "SK_ID_CURR"}
    overlap = forbidden & set(frame.columns)
    if overlap:
        raise RuntimeError(f"Synthetic generator produced forbidden columns: {sorted(overlap)}")
    return frame

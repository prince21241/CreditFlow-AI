"""Reproducible exploratory plots. Figures describe the frame that is passed in."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from creditflow.data.features import FEATURE_FORMULAS

CORRELATION_COLUMNS = (
    "TARGET",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "AGE_YEARS",
    "EMPLOYMENT_DURATION_YEARS",
    "CREDIT_TO_INCOME",
    "ANNUITY_TO_INCOME",
    "CNT_FAM_MEMBERS",
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _hist(series: pd.Series, title: str, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        ax.text(0.5, 0.5, "No finite values", ha="center", va="center")
    else:
        sns.histplot(values, bins=30, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    _save(fig, path)


def run_eda(
    frame: pd.DataFrame,
    figures_dir: Path,
    *,
    id_column: str,
    target_column: str,
    protected_columns: list[str],
) -> dict[str, Any]:
    """Write figures for one table and return only statistics computed from that table."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "duplicate_ids": int(frame[id_column].duplicated().sum()) if id_column in frame.columns else None,
        "figures": [],
        "notes": [
            "Plots describe the frame passed to run_eda. They are not model-selection results.",
        ],
    }

    if target_column in frame.columns:
        counts = frame[target_column].value_counts(dropna=False).sort_index()
        summary["target_counts"] = {str(key): int(value) for key, value in counts.items()}
        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518"])
        ax.set_title(f"{target_column} distribution")
        ax.set_xlabel(target_column)
        ax.set_ylabel("rows")
        path = figures_dir / "target_distribution.png"
        _save(fig, path)
        summary["figures"].append(path.name)

    missing_fraction = frame.isna().mean().sort_values(ascending=False).head(20)
    summary["top_missing_fraction"] = {str(key): float(value) for key, value in missing_fraction.items()}
    fig, ax = plt.subplots(figsize=(8, 5))
    missing_fraction.sort_values().plot(kind="barh", ax=ax, color="#4C78A8")
    ax.set_title("Highest missing fractions (up to 20 columns)")
    ax.set_xlabel("fraction missing")
    path = figures_dir / "missingness.png"
    _save(fig, path)
    summary["figures"].append(path.name)

    plot_specs = [
        ("AMT_INCOME_TOTAL", "Income distribution", "AMT_INCOME_TOTAL", "income_distribution.png"),
        ("AMT_CREDIT", "Credit amount distribution", "AMT_CREDIT", "credit_distribution.png"),
        (
            "EMPLOYMENT_DURATION_YEARS",
            "Employment duration in years",
            "EMPLOYMENT_DURATION_YEARS",
            "employment_duration.png",
        ),
        ("CREDIT_TO_INCOME", "Credit-to-income ratio", "CREDIT_TO_INCOME", "credit_to_income.png"),
    ]
    for column, title, xlabel, filename in plot_specs:
        if column not in frame.columns:
            summary["notes"].append(f"Skipped {filename}; {column} is not on this frame.")
            continue
        path = figures_dir / filename
        _hist(frame[column], title, xlabel, path)
        summary["figures"].append(filename)

    available = [column for column in CORRELATION_COLUMNS if column in frame.columns]
    if len(available) >= 2:
        corr = frame[available].apply(pd.to_numeric, errors="coerce").corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, ax=ax, cmap="vlag", center=0)
        ax.set_title("Correlations among selected numeric columns")
        path = figures_dir / "correlation_heatmap.png"
        _save(fig, path)
        summary["figures"].append(path.name)
        summary["correlation_columns"] = available

    present_protected = [column for column in protected_columns if column in frame.columns]
    summary["protected_columns_present"] = present_protected
    summary["feature_formulas"] = dict(FEATURE_FORMULAS)
    summary["notes"].append(
        "AMT_CREDIT is the loan credit amount on this table. "
        "There is no separate requested-limit column in application_train.csv."
    )
    return summary

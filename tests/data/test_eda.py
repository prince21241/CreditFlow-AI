"""EDA functions write figures from the frame they are given."""

from __future__ import annotations

from creditflow.data.eda import run_eda
from creditflow.data.features import add_financial_features
from tests.data.conftest import make_applications


def test_run_eda_writes_figures_and_only_reports_this_frame(tmp_path):
    frame = add_financial_features(make_applications(40, seed=5))
    summary = run_eda(
        frame,
        tmp_path,
        id_column="SK_ID_CURR",
        target_column="TARGET",
        protected_columns=["CODE_GENDER"],
    )
    assert summary["n_rows"] == 40
    assert (tmp_path / "target_distribution.png").is_file()
    assert (tmp_path / "correlation_heatmap.png").is_file()
    assert summary["protected_columns_present"] == ["CODE_GENDER"]
    assert "employment_duration.png" in summary["figures"]

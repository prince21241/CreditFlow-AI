"""End-to-end pipeline on fixtures, and the real-data command when files are absent."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from creditflow.data.pipeline import run_pipeline
from tests.data.conftest import ROOT, make_applications, write_config


def _stage(tmp_path: Path) -> Path:
    config_path = write_config(tmp_path, tmp_path)
    raw_dir = config_path.parents[1] / "data" / "raw"
    make_applications(200, seed=3).to_csv(raw_dir / "application_train.csv", index=False)
    make_applications(40, seed=4, labeled=False).to_csv(raw_dir / "application_test.csv", index=False)
    return config_path


def test_pipeline_writes_splits_reports_and_does_not_fit(tmp_path):
    config_path = _stage(tmp_path)
    metadata = run_pipeline(config_path)
    root = config_path.parents[1]
    assert metadata["preprocessing_fitted"] is False
    assert metadata["competition_test_used_as_labeled_evaluation"] is False
    assert metadata["split_sizes"]["train"] + metadata["split_sizes"]["validation"] + metadata[
        "split_sizes"
    ]["holdout_test"] == 200
    processed = root / "data" / "processed"
    assert (processed / "train.csv").is_file()
    assert (processed / "validation.csv").is_file()
    assert (processed / "holdout_test.csv").is_file()
    lock = json.loads((processed / "test_lock.json").read_text(encoding="utf-8"))
    assert lock["locked"] is True
    assert lock["n_ids"] == metadata["split_sizes"]["holdout_test"]
    quality = json.loads(
        (root / "reports" / "data_quality" / "processed_labeled_quality.json").read_text(encoding="utf-8")
    )
    assert quality["ok"] is True
    assert quality["preprocessing_fitted"] is False
    figures = list((root / "reports" / "figures").glob("*.png"))
    assert {path.name for path in figures} >= {
        "target_distribution.png",
        "missingness.png",
        "income_distribution.png",
        "credit_distribution.png",
        "credit_to_income.png",
        "correlation_heatmap.png",
    }
    assert "CODE_GENDER" not in metadata["default_predictive_features"]
    assert "TARGET" not in metadata["default_predictive_features"]


def test_prepare_data_exits_2_when_home_credit_files_are_absent():
    completed = subprocess.run(
        [sys.executable, "scripts/prepare_data.py", "--config", "configs/data_config.yaml"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "Missing" in completed.stderr
    assert "fabricat" in completed.stderr.lower() or "No dataset was fabricated" in completed.stderr


def test_download_refuses_without_credentials():
    completed = subprocess.run(
        [sys.executable, "scripts/download_home_credit.py", "--config", "configs/data_config.yaml"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT / "src")},
    )
    assert completed.returncode == 2
    assert "KAGGLE_USERNAME" in completed.stderr
    assert not (ROOT / "data" / "raw" / "application_train.csv").exists()


def test_generate_synthetic_script(tmp_path):
    output = tmp_path / "people.csv"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/generate_synthetic.py",
            "--config",
            "configs/data_config.yaml",
            "--n",
            "1000",
            "--seed",
            "42",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    text = output.read_text(encoding="utf-8")
    assert text.count("\n") == 1001
    assert "TARGET" not in text.splitlines()[0]

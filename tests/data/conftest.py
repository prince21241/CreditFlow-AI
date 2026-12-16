"""Shared Home Credit-shaped fixtures. These are not the Kaggle files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from creditflow.config import load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def repo_config():
    return load_config(ROOT / "configs" / "data_config.yaml")


def make_applications(
    n: int = 200,
    *,
    seed: int = 7,
    positive_rate: float = 0.2,
    labeled: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_positive = int(round(n * positive_rate))
    target = np.array([1] * n_positive + [0] * (n - n_positive))
    rng.shuffle(target)
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100_000, 100_000 + n),
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], size=n),
            "CODE_GENDER": rng.choice(["M", "F"], size=n),
            "AMT_INCOME_TOTAL": rng.uniform(20_000, 200_000, size=n),
            "AMT_CREDIT": rng.uniform(50_000, 800_000, size=n),
            "AMT_ANNUITY": rng.uniform(5_000, 40_000, size=n),
            "AMT_GOODS_PRICE": rng.uniform(40_000, 700_000, size=n),
            "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner", "Commercial associate"], size=n),
            "NAME_EDUCATION_TYPE": rng.choice(["Secondary / secondary special", "Higher education"], size=n),
            "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married"], size=n),
            "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents"], size=n),
            "DAYS_BIRTH": rng.integers(-22_000, -7_500, size=n),
            "DAYS_EMPLOYED": rng.integers(-8_000, -30, size=n),
            "OCCUPATION_TYPE": rng.choice(["Laborers", "Sales staff", "Core staff"], size=n),
            "CNT_FAM_MEMBERS": rng.integers(1, 6, size=n),
            "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "School", "Self-employed"], size=n),
            "EXT_SOURCE_1": rng.uniform(0, 1, size=n),
            "EXT_SOURCE_2": rng.uniform(0, 1, size=n),
            "EXT_SOURCE_3": rng.uniform(0, 1, size=n),
        }
    )
    if labeled:
        frame.insert(1, "TARGET", target)
    return frame


def write_config(tmp_path: Path, raw_dir: Path) -> Path:
    source = yaml.safe_load((ROOT / "configs" / "data_config.yaml").read_text(encoding="utf-8"))
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    for name in ("raw", "interim", "processed", "synthetic"):
        (root / "data" / name).mkdir(parents=True)
    for name in ("figures", "data_quality"):
        (root / "reports" / name).mkdir(parents=True)
    source["paths"] = {
        "raw_dir": "data/raw",
        "interim_dir": "data/interim",
        "processed_dir": "data/processed",
        "synthetic_dir": "data/synthetic",
        "figures_dir": "reports/figures",
        "quality_dir": "reports/data_quality",
    }
    config_path = root / "configs" / "data_config.yaml"
    config_path.write_text(yaml.safe_dump(source), encoding="utf-8")
    # raw_dir argument lets callers stage files before or after; the config root is `root`.
    del raw_dir
    return config_path

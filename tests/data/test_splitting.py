"""Split reproducibility, coverage, and class balance."""

from __future__ import annotations

from creditflow.config import load_config
from creditflow.data.features import add_financial_features
from creditflow.data.preprocessing import clean_applications
from creditflow.data.splitting import split_labeled
from tests.data.conftest import ROOT, make_applications


def _prepare(seed_frame: int = 11):
    config = load_config(ROOT / "configs" / "data_config.yaml")
    frame = make_applications(200, seed=seed_frame, positive_rate=0.2)
    cleaned, _notes = clean_applications(frame, config)
    return config, add_financial_features(cleaned)


def test_split_is_reproducible_and_disjoint():
    config, featured = _prepare()
    first = split_labeled(featured, config)
    second = split_labeled(featured, config)
    for name in ("train", "validation", "holdout_test"):
        assert first[name]["SK_ID_CURR"].tolist() == second[name]["SK_ID_CURR"].tolist()
    ids = [set(part["SK_ID_CURR"]) for part in first.values()]
    assert ids[0].isdisjoint(ids[1])
    assert ids[0].isdisjoint(ids[2])
    assert ids[1].isdisjoint(ids[2])
    assert set().union(*ids) == set(featured["SK_ID_CURR"])


def test_split_sizes_and_class_balance():
    config, featured = _prepare()
    parts = split_labeled(featured, config)
    total = len(featured)
    assert abs(len(parts["train"]) / total - 0.70) < 0.03
    assert abs(len(parts["validation"]) / total - 0.15) < 0.03
    assert abs(len(parts["holdout_test"]) / total - 0.15) < 0.03
    overall = featured["TARGET"].mean()
    for part in parts.values():
        assert abs(part["TARGET"].mean() - overall) < 0.05


def test_different_seed_changes_membership():
    config, featured = _prepare()
    original = split_labeled(featured, config)
    config["split"]["seed"] = 99
    other = split_labeled(featured, config)
    assert set(original["train"]["SK_ID_CURR"]) != set(other["train"]["SK_ID_CURR"])

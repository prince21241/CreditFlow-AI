"""Optional Home Credit download. Refuses to run without credentials."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditflow.config import configured_path, load_config  # noqa: E402
from creditflow.logging_utils import get_logger  # noqa: E402

logger = get_logger("creditflow.download_home_credit")

MANUAL = (
    "Download application_train.csv and application_test.csv from "
    "https://www.kaggle.com/competitions/home-credit-default-risk/data "
    "after signing in and accepting the competition rules, then place both files in data/raw/. "
    "This script did not download a dataset."
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Home Credit files with the Kaggle CLI.")
    parser.add_argument("--config", default="configs/data_config.yaml")
    args = parser.parse_args(argv)
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if not username or not key:
        logger.error("KAGGLE_USERNAME and KAGGLE_KEY are not both set. %s", MANUAL)
        return 2
    if shutil.which("kaggle") is None:
        logger.error("The kaggle CLI is not installed. %s", MANUAL)
        return 2

    config = load_config(args.config)
    raw_dir = configured_path(config, "paths", "raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = [config["dataset"]["train_file"], config["dataset"]["test_file"]]
    for filename in files:
        command = [
            "kaggle",
            "competitions",
            "download",
            "-c",
            "home-credit-default-risk",
            "-f",
            filename,
            "-p",
            str(raw_dir),
        ]
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            logger.error("Kaggle CLI failed for %s with exit code %s. %s", filename, completed.returncode, MANUAL)
            return completed.returncode or 2
        logger.info("Kaggle CLI finished for %s", filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

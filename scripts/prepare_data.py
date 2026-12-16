"""Run the phase 1 data pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditflow.data.errors import DataPipelineError  # noqa: E402
from creditflow.data.pipeline import run_pipeline  # noqa: E402
from creditflow.logging_utils import get_logger  # noqa: E402

logger = get_logger("creditflow.prepare_data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the CreditFlow phase 1 datasets.")
    parser.add_argument("--config", required=True, help="Path to configs/data_config.yaml")
    args = parser.parse_args(argv)
    try:
        run_pipeline(args.config)
    except DataPipelineError as exc:
        logger.error("%s", exc)
        return exc.exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Write a separate synthetic applicant file. It is not mixed into training data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditflow.config import configured_path, load_config  # noqa: E402
from creditflow.data.synthetic import generate_applicants  # noqa: E402
from creditflow.logging_utils import get_logger  # noqa: E402

logger = get_logger("creditflow.generate_synthetic")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate fictional credit applicants.")
    parser.add_argument("--config", required=True, help="Path to configs/data_config.yaml")
    parser.add_argument("--n", type=int, default=None, help="Number of applicants. Defaults to the config.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed. Defaults to the config.")
    parser.add_argument("--output", type=Path, default=None, help="CSV path. Defaults to data/synthetic/.")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    n_applicants = args.n if args.n is not None else int(config["synthetic"]["n_applicants"])
    seed = args.seed if args.seed is not None else int(config["synthetic"]["seed"])
    if args.output is None:
        output = configured_path(config, "paths", "synthetic_dir") / "synthetic_applicants.csv"
    else:
        output = args.output
    frame = generate_applicants(n_applicants, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    logger.info("Wrote %s synthetic applicants to %s", len(frame), output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

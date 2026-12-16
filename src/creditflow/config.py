"""Load the phase 1 YAML config and resolve paths from the repository root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """The YAML config is missing or not a mapping."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load config and attach the repository root.

    Relative data paths in the file are resolved from the repository root
    (the parent of the ``configs`` directory), not from the process cwd.
    """
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ConfigError(f"Config must be a YAML mapping: {config_path}")
    root = config_path.resolve().parent.parent
    loaded["_root"] = root
    loaded["_config_path"] = config_path.resolve()
    return loaded


def project_path(config: dict[str, Any], relative: str) -> Path:
    return Path(config["_root"]) / relative


def configured_path(config: dict[str, Any], section: str, key: str) -> Path:
    return project_path(config, str(config[section][key]))

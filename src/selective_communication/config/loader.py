"""JSON configuration loading helpers."""

import json
from pathlib import Path

from .schemas import EnvironmentConfig


def load_environment_config(path: str | Path) -> EnvironmentConfig:
    """Load and validate an environment configuration from a JSON file."""

    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        return EnvironmentConfig.from_mapping(json.load(handle))


def save_environment_config(config: EnvironmentConfig, path: str | Path) -> None:
    """Write a JSON-friendly environment configuration."""

    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config.to_mapping(), handle, indent=2)
        handle.write("\n")

"""Loads config/config.yaml and resolves paths from the project root."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config" / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"] = {name: ROOT / p for name, p in config["paths"].items()}
    return config

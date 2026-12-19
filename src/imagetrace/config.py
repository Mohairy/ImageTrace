"""Load the shared YAML configuration with recursive overrides."""

from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("configs/default.yaml")


def _read_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return config


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=DEFAULT_CONFIG):
    """Load defaults, then merge the requested YAML file over them."""
    return _merge(_read_yaml(DEFAULT_CONFIG), _read_yaml(path))

"""Load YAML config files into validated Pydantic models.

Every config in ``configs/`` is described by a subclass of :class:`StrictModel`,
so typos and unknown keys fail loudly instead of being silently ignored.
"""

from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict

M = TypeVar("M", bound=BaseModel)


class StrictModel(BaseModel):
    """Base for all configs: unknown keys are errors and values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ConfigError(ValueError):
    """Raised when a config file is missing, unreadable or not a YAML mapping."""


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file that must contain a mapping at the top level."""
    if not path.is_file():
        raise ConfigError(f"config file not found or not a file: {path}")
    try:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping at the top level: {path}")
    return data


def load_config(path: str | Path, model: type[M]) -> M:
    """Load ``path`` and validate it against ``model``."""
    return model.model_validate(read_yaml(Path(path)))

"""Pydantic model for configs/data.yaml."""

from pathlib import Path

from pydantic import Field

from toolsense.config import StrictModel


class SourceConfig(StrictModel):
    """Where the raw dataset comes from, pinned to an exact revision and file hash."""

    repo_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DataConfig(StrictModel):
    source: SourceConfig
    raw_dir: Path

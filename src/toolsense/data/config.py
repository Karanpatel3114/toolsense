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


class TokenizerConfig(StrictModel):
    """Tokenizer used to count tokens for the length filter."""

    repo_id: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")


class FilterConfig(StrictModel):
    max_tokens: int = Field(gt=0)


class SplitConfig(StrictModel):
    seed: int
    dev_fraction: float = Field(gt=0, lt=0.5)
    test_fraction: float = Field(gt=0, lt=0.5)
    max_heldout_usage: int = Field(gt=0)
    train_max_per_prompt: int = Field(gt=0)


class HubConfig(StrictModel):
    dataset_repo: str = Field(pattern=r"^[A-Za-z0-9._-]+$")


class DataConfig(StrictModel):
    source: SourceConfig
    raw_dir: Path
    processed_dir: Path
    tokenizer: TokenizerConfig
    filter: FilterConfig
    split: SplitConfig
    hub: HubConfig

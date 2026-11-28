"""Download and read Glaive function-calling v2 at a pinned revision.

The raw file is a JSON list of ``{"system": ..., "chat": ...}`` records. It is
stored under ``data/raw/`` (gitignored) and verified against a pinned SHA-256.
"""

import hashlib
import json
import logging
from pathlib import Path

from pydantic import TypeAdapter

from toolsense.config import StrictModel
from toolsense.data.config import SourceConfig

logger = logging.getLogger(__name__)


class RawRecord(StrictModel):
    """One Glaive conversation exactly as published."""

    system: str
    chat: str


_RAW_LIST = TypeAdapter(list[RawRecord])


class ChecksumError(ValueError):
    """Raised when a raw file does not match its pinned SHA-256."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_raw(source: SourceConfig, raw_dir: Path) -> Path:
    """Download the pinned raw file into ``raw_dir`` (skipped if already present)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=source.repo_id,
        filename=source.filename,
        repo_type="dataset",
        revision=source.revision,
        local_dir=raw_dir,
    )
    return Path(path)


def read_raw(path: Path, expected_sha256: str | None = None) -> list[RawRecord]:
    """Read and validate raw records, optionally checking the file's SHA-256 first."""
    if expected_sha256 is not None:
        actual = sha256_of(path)
        if actual != expected_sha256:
            raise ChecksumError(f"{path} has sha256 {actual}, expected {expected_sha256}")
    records = _RAW_LIST.validate_python(json.loads(path.read_text(encoding="utf-8")))
    logger.info("read %d raw records from %s", len(records), path)
    return records


def load_raw(source: SourceConfig, raw_dir: Path) -> list[RawRecord]:
    """Download (if needed), verify and read the pinned raw dataset."""
    return read_raw(download_raw(source, raw_dir), expected_sha256=source.sha256)

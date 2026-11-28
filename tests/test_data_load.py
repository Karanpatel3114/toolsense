import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from toolsense.config import load_config
from toolsense.data.config import DataConfig
from toolsense.data.load import ChecksumError, read_raw, sha256_of

FIXTURE = Path(__file__).parent / "fixtures" / "glaive_sample.json"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


def test_data_config_pins_revision_and_hash() -> None:
    cfg = load_config(CONFIG, DataConfig)
    assert cfg.source.repo_id == "glaiveai/glaive-function-calling-v2"
    assert len(cfg.source.revision) == 40
    assert len(cfg.source.sha256) == 64


def test_read_raw_returns_records() -> None:
    records = read_raw(FIXTURE)
    assert len(records) == 4
    assert records[0].chat.startswith("USER:")
    assert records[2].system.startswith("SYSTEM:")


def test_read_raw_accepts_matching_checksum() -> None:
    assert len(read_raw(FIXTURE, expected_sha256=sha256_of(FIXTURE))) == 4


def test_read_raw_rejects_wrong_checksum() -> None:
    with pytest.raises(ChecksumError):
        read_raw(FIXTURE, expected_sha256="0" * 64)


def test_read_raw_rejects_records_with_missing_fields(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('[{"system": "SYSTEM: hi"}]', encoding="utf-8")
    with pytest.raises(ValidationError):
        read_raw(bad)


def test_download_raw_uses_pinned_revision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from toolsense.data import load

    seen: dict[str, object] = {}

    def fake_download(**kwargs: object) -> str:
        seen.update(kwargs)
        target = tmp_path / "raw.json"
        shutil.copy(FIXTURE, target)
        return str(target)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    cfg = load_config(CONFIG, DataConfig)
    source = cfg.source.model_copy(update={"sha256": sha256_of(FIXTURE)})
    records = load.load_raw(source, tmp_path)
    assert len(records) == 4
    assert seen["revision"] == cfg.source.revision
    assert seen["repo_type"] == "dataset"

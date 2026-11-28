import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from toolsense.config import load_config
from toolsense.data.config import DataConfig
from toolsense.data.publish import UPLOAD_FILES, PublicRepoError, publish, render_card, stage

ROOT = Path(__file__).resolve().parents[1]


class FakeHub:
    def __init__(self, private: bool) -> None:
        self.private = private
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def whoami(self) -> dict[str, Any]:
        return {"name": "someone"}

    def create_repo(self, repo_id: str, **kw: Any) -> None:
        self.calls.append(("create_repo", {"repo_id": repo_id, **kw}))

    def repo_info(self, repo_id: str, **kw: Any) -> SimpleNamespace:
        return SimpleNamespace(private=self.private)

    def upload_folder(self, **kw: Any) -> None:
        self.calls.append(("upload_folder", kw))


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    for name in UPLOAD_FILES:
        (tmp_path / name).write_text("{}\n")
    dropped = {"no_tools": 5, "duplicate": 2, "too_long": 0}
    filter_report = {"total": 10, "kept": 3, "dropped": dropped}
    split_report = {
        "seed": 42,
        "examples": {"train": 2, "dev": 1, "test": 0},
        "with_calls": {"train": 1, "dev": 1, "test": 0},
        "tools": {"train": 4, "dev": 1, "test": 1},
    }
    (tmp_path / "filter_report.json").write_text(json.dumps(filter_report))
    (tmp_path / "split_report.json").write_text(json.dumps(split_report))
    return tmp_path


@pytest.fixture
def cfg() -> DataConfig:
    return load_config(ROOT / "configs" / "data.yaml", DataConfig)


def test_card_contains_revision_counts_and_provenance(cfg: DataConfig, processed: Path) -> None:
    card = render_card(cfg, processed)
    assert card.startswith("---\nlicense: apache-2.0")
    assert cfg.source.revision in card
    assert "| dropped: no_tools | 5 |" in card
    assert "too_long" not in card  # zero counts are left out
    assert "| train | 2 | 1 | 1 | 4 |" in card
    assert "no hosted model API" in card
    assert "{" not in card.split("## Format")[0]  # every placeholder was filled


def test_stage_copies_files_and_card(cfg: DataConfig, processed: Path, tmp_path: Path) -> None:
    staging = stage(cfg, processed, tmp_path / "hub")
    assert {p.name for p in staging.iterdir()} == {*UPLOAD_FILES, "README.md"}


def test_publish_creates_private_repo_and_uploads(cfg: DataConfig, processed: Path) -> None:
    hub = FakeHub(private=True)
    repo_id = publish(hub, cfg, stage(cfg, processed, processed / "hub"))
    assert repo_id == "someone/toolsense-data"
    create = dict(hub.calls)["create_repo"]
    assert create["private"] is True and create["repo_type"] == "dataset"
    assert dict(hub.calls)["upload_folder"]["repo_id"] == repo_id


def test_publish_refuses_public_repo(cfg: DataConfig, processed: Path) -> None:
    hub = FakeHub(private=False)
    with pytest.raises(PublicRepoError):
        publish(hub, cfg, stage(cfg, processed, processed / "hub"))
    assert all(name != "upload_folder" for name, _ in hub.calls)


def test_stage_includes_augmented_sets_and_card_section(
    cfg: DataConfig, processed: Path, tmp_path: Path
) -> None:
    from toolsense.data.publish import AUGMENTED_FILES

    aug = tmp_path / "augmented"
    aug.mkdir()
    for name in AUGMENTED_FILES:
        (aug / name).write_text("{}\n")
    report = {
        "seed": 9,
        "train_size": 10,
        "available": {"schema": 10, "distractor": 6, "values": 3, "refusal": 7},
        "used_in_augmented_set": {
            "schema": 2,
            "distractor": 1,
            "values": 1,
            "refusal": 1,
            "original": 5,
        },
        "with_calls": {"plain": 6, "augmented": 7},
    }
    (aug / "augment_report.json").write_text(json.dumps(report))
    staging = stage(cfg, processed, tmp_path / "hub", aug)
    assert {*AUGMENTED_FILES} <= {p.name for p in staging.iterdir()}
    card = (staging / "README.md").read_text()
    assert "| distractor | 6 | 1 |" in card
    assert "| augmented | 10 | 7 | 3 |" in card
    assert "Not added yet" not in card

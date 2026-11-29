import hashlib
import tarfile
from pathlib import Path

import pytest

from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.export import (
    ChecksumError,
    LlamaCpp,
    ReleaseConfig,
    copy_base_files,
    fetch_binaries,
    find_binary,
    gguf_name,
)

ROOT = Path(__file__).parents[1]


def test_release_config_points_at_a_pinned_adapter() -> None:
    cfg = load_config(ROOT / "configs" / "release.yaml", ReleaseConfig)
    spec = load_config(ROOT / cfg.eval_config, EvalConfig).models[cfg.adapter]
    assert spec.adapter and len(spec.revision) == 40
    assert "Q4_K_M" in cfg.quantizations and set(cfg.smoke.quantizations) <= set(cfg.quantizations)


def test_gguf_name() -> None:
    assert gguf_name("Q4_K_M") == "toolsense-phi4mini-Q4_K_M.gguf"


def _archive(tmp_path: Path) -> tuple[Path, str]:
    src = tmp_path / "src" / "build" / "bin"
    src.mkdir(parents=True)
    (src / "llama-quantize").write_text("#!/bin/sh\n")
    (src / "llama-server").write_text("#!/bin/sh\n")
    archive = tmp_path / "bin.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tmp_path / "src" / "build", arcname="build")
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def test_fetch_binaries_checks_sha_and_finds_the_folder(tmp_path: Path) -> None:
    archive, sha = _archive(tmp_path)
    cfg = LlamaCpp(commit="a" * 40, binary_url=archive.as_uri(), binary_sha256=sha)
    work = tmp_path / "work"
    work.mkdir()
    bin_dir = fetch_binaries(cfg, work)
    assert (bin_dir / "llama-server").is_file()
    assert find_binary(work, "llama-quantize").parent == bin_dir


def test_fetch_binaries_rejects_a_wrong_checksum(tmp_path: Path) -> None:
    archive, _ = _archive(tmp_path)
    cfg = LlamaCpp(commit="a" * 40, binary_url=archive.as_uri(), binary_sha256="0" * 64)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ChecksumError):
        fetch_binaries(cfg, work)


def test_copy_base_files_never_copies_weights(tmp_path: Path) -> None:
    snapshot, merged = tmp_path / "snapshot", tmp_path / "merged"
    snapshot.mkdir()
    merged.mkdir()
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model-00001-of-00002.safetensors",
        "model.safetensors.index.json",
        "README.md",
    ]:
        (snapshot / name).write_text("base")
    (merged / "model-00001-of-00002.safetensors").write_text("merged")
    copied = copy_base_files(snapshot, merged)
    assert copied == [
        "chat_template.jinja",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    assert (merged / "model-00001-of-00002.safetensors").read_text() == "merged"
    assert not (merged / "model.safetensors.index.json").exists()

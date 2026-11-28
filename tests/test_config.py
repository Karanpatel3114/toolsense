from pathlib import Path

import pytest
from pydantic import ValidationError

from toolsense.config import ConfigError, StrictModel, load_config


class Inner(StrictModel):
    rank: int


class Example(StrictModel):
    name: str
    seed: int = 0
    lora: Inner


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_valid_yaml_into_model(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, "name: run\nlora:\n  rank: 16\n"), Example)
    assert cfg == Example(name="run", seed=0, lora=Inner(rank=16))


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "name: run\nlora: {rank: 8}\nlearning_rat: 1\n"), Example)


def test_wrong_type_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "name: run\nlora: {rank: sixteen}\n"), Example)


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml", Example)


def test_non_mapping_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write(tmp_path, "- a\n- b\n"), Example)


def test_configs_are_immutable(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, "name: run\nlora: {rank: 8}\n"), Example)
    with pytest.raises(ValidationError):
        cfg.name = "other"  # type: ignore[misc]


def test_env_example_has_only_dummy_values() -> None:
    env = Path(__file__).resolve().parents[1] / ".env.example"
    lines = [ln for ln in env.read_text().splitlines() if ln and not ln.startswith("#")]
    keys = {ln.split("=", 1)[0] for ln in lines}
    assert {"HF_TOKEN", "WANDB_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"} <= keys
    for ln in lines:
        value = ln.split("=", 1)[1]
        assert "dummy" in value or "your-" in value or value.startswith("https://"), ln

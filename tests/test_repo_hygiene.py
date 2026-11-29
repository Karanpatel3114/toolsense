"""Repository-level checks that keep secrets out of tracked files."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_NON_DUMMY = {"your-hf-username", "https://cloud.langfuse.com"}


def test_env_example_has_only_dummy_values() -> None:
    lines = [
        ln
        for ln in (ROOT / ".env.example").read_text().splitlines()
        if ln and not ln.startswith("#")
    ]
    keys = {ln.split("=", 1)[0] for ln in lines}
    assert {"HF_TOKEN", "WANDB_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"} <= keys
    for ln in lines:
        value = ln.split("=", 1)[1]
        assert "dummy" in value or value in ALLOWED_NON_DUMMY, ln


def test_pins_are_exact_versions() -> None:
    import yaml

    pins = yaml.safe_load((ROOT / "configs" / "pins.yaml").read_text())
    assert {"install", "image"} <= set(pins)
    for section in ("install", "image"):
        for name, version in pins[section].items():
            assert isinstance(version, str) and version[0].isdigit(), (name, version)
            assert not any(c in version for c in "<>=~^*"), (name, version)
    assert {"unsloth", "transformers", "trl", "peft", "bitsandbytes"} <= set(pins["install"])


def test_docker_context_excludes_secrets_data_and_models() -> None:
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    for entry in [".env", "kaggle.json", "data/", "models/", "*.gguf", ".git/"]:
        assert entry in ignored, entry

from pathlib import Path
from typing import Any

from toolsense.config import load_config
from toolsense.prompting import ChatMessage, target_text
from toolsense.schema import Example, Message, Tool, ToolCall
from toolsense.train.config import TrainConfig
from toolsense.train.data import sft_texts, smoke_subset
from toolsense.train.sft import latest_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    def apply_chat_template(self, conversation: list[ChatMessage], **kwargs: Any) -> str:
        return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in conversation)


def ex(i: int) -> Example:
    return Example(
        id=f"t{i}",
        tools=[Tool(name="get_time")],
        messages=[Message(role="user", content=f"time {i}?")],
        target_calls=[ToolCall(name="get_time")] if i % 2 else [],
    )


def test_train_config_loads_with_t4_safe_settings() -> None:
    cfg = load_config(ROOT / "configs" / "train_sft.yaml", TrainConfig)
    assert cfg.base_model.load_in_4bit and cfg.base_model.max_seq_length == 1024
    assert cfg.smoke.examples == 200 and cfg.smoke.max_steps == 20
    assert cfg.train_data.filename == "train_plain.jsonl"
    assert cfg.training.save_steps < cfg.training.max_steps


def test_smoke_subset_is_fixed_and_bounded() -> None:
    data = [ex(i) for i in range(50)]
    a, b = smoke_subset(data, 10, seed=1), smoke_subset(data, 10, seed=1)
    assert a == b and len(a) == 10
    assert smoke_subset(data, 100, seed=1) == data


def test_sft_texts_end_with_the_gold_answer() -> None:
    records = sft_texts([ex(1), ex(2)], FakeTokenizer())
    assert records[0]["id"] == "t1"
    assert records[0]["text"].endswith(f"<|assistant|>{target_text(ex(1).target_calls)}<|end|>")
    assert records[1]["text"].endswith("<|assistant|>[]<|end|>")
    assert records[0]["text"].startswith("<|system|>")


def test_latest_checkpoint_picks_the_highest_step(tmp_path: Path) -> None:
    assert latest_checkpoint(tmp_path) is None
    for step in (200, 1000, 400):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert latest_checkpoint(tmp_path) == tmp_path / "checkpoint-1000"


def test_each_run_gets_its_own_adapter_repo() -> None:
    from toolsense.train.config import adapter_repo_name

    cfg = load_config(ROOT / "configs" / "train_sft.yaml", TrainConfig)
    augmented = cfg.model_copy(update={"run_name": "sft-augmented"})
    assert adapter_repo_name(cfg) == "toolsense-phi4mini-sft-plain"
    assert adapter_repo_name(augmented) != adapter_repo_name(cfg)


FINGERPRINT = {"run_name": "sft-plain", "smoke": False, "config_sha256": "abc"}


def write_meta(folder: Path, meta: dict[str, object]) -> None:
    import json

    from toolsense.train.sft import RUN_META

    folder.mkdir(parents=True, exist_ok=True)
    (folder / RUN_META).write_text(json.dumps(meta))


def test_resume_prefers_local_checkpoint_and_reads_its_step(tmp_path: Path) -> None:
    import json

    from toolsense.train.sft import checkpoint_step, checkpoint_to_resume

    out, resume_dir = tmp_path / "run", tmp_path / "resume"
    assert checkpoint_to_resume(out, None, resume_dir, FINGERPRINT) is None
    ckpt = out / "checkpoint-400"
    ckpt.mkdir(parents=True)
    (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 400}))
    write_meta(out, FINGERPRINT)
    assert checkpoint_to_resume(out, "someone/repo", resume_dir, FINGERPRINT) == ckpt
    assert checkpoint_step(ckpt) == 400


def test_stale_checkpoint_from_another_config_is_refused(tmp_path: Path) -> None:
    import pytest

    from toolsense.train.sft import StaleCheckpointError, checkpoint_to_resume

    out = tmp_path / "run"
    (out / "checkpoint-1000").mkdir(parents=True)
    write_meta(out, {**FINGERPRINT, "config_sha256": "different"})
    with pytest.raises(StaleCheckpointError):
        checkpoint_to_resume(out, None, tmp_path / "resume", FINGERPRINT)


def test_resume_from_hub_needs_state_and_matching_meta(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import huggingface_hub
    import pytest

    from toolsense.train.sft import StaleCheckpointError, checkpoint_to_resume

    resume_dir = tmp_path / "resume"

    def fake_download(repo: str, allow_patterns: list[str], local_dir: Path) -> str:
        (Path(local_dir) / "last-checkpoint").mkdir(parents=True, exist_ok=True)
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    out = tmp_path / "run"
    assert checkpoint_to_resume(out, "someone/repo", resume_dir, FINGERPRINT) is None
    (resume_dir / "last-checkpoint" / "trainer_state.json").write_text('{"global_step": 600}')
    with pytest.raises(StaleCheckpointError):  # no metadata: can't prove it's the same run
        checkpoint_to_resume(out, "someone/repo", resume_dir, FINGERPRINT)
    write_meta(resume_dir, FINGERPRINT)
    found = checkpoint_to_resume(out, "someone/repo", resume_dir, FINGERPRINT)
    assert found == resume_dir / "last-checkpoint"


def test_fingerprint_changes_with_config_and_mode() -> None:
    from toolsense.train.sft import run_fingerprint

    cfg = load_config(ROOT / "configs" / "train_sft.yaml", TrainConfig)
    other = cfg.model_copy(update={"run_name": "sft-augmented"})
    assert run_fingerprint(cfg, False) == run_fingerprint(cfg, False)
    assert run_fingerprint(cfg, False) != run_fingerprint(cfg, True)
    assert (
        run_fingerprint(cfg, False)["config_sha256"]
        != run_fingerprint(other, False)["config_sha256"]
    )


def test_ablation_configs_differ_only_in_run_name_and_data() -> None:
    plain = load_config(ROOT / "configs" / "train_sft.yaml", TrainConfig).model_dump()
    augmented = load_config(ROOT / "configs" / "train_sft_augmented.yaml", TrainConfig).model_dump()
    assert plain["train_data"].pop("filename") == "train_plain.jsonl"
    assert augmented["train_data"].pop("filename") == "train_augmented.jsonl"
    assert (plain.pop("run_name"), augmented.pop("run_name")) == ("sft-plain", "sft-augmented")
    assert plain == augmented  # same model, LoRA, steps, seed, data revision


def test_rank_study_configs_differ_only_in_rank() -> None:
    dumps = {}
    for r in (8, 16, 32):
        cfg = load_config(ROOT / "configs" / "rank_study" / f"rank{r}.yaml", TrainConfig)
        assert (cfg.lora.r, cfg.lora.alpha, cfg.run_name) == (r, 2 * r, f"rank{r}")
        assert cfg.train_subset == 6400 and cfg.wandb_group == "rank-study"
        dump = cfg.model_dump()
        for key in ("run_name",):
            dump.pop(key)
        dump["lora"].pop("r")
        dump["lora"].pop("alpha")
        dumps[r] = dump
    assert dumps[8] == dumps[16] == dumps[32]  # same data, steps, seed and everything else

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

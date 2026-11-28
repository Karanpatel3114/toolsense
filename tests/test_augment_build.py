import json
from pathlib import Path

import pytest

from toolsense.augment import build
from toolsense.augment.build import AUGMENTATIONS, AugmentReport, generate, mix
from toolsense.augment.config import AugmentConfig
from toolsense.config import load_config
from toolsense.data.build import read_jsonl, write_jsonl
from toolsense.schema import Example, Message, Tool, ToolCall

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "augment.yaml", AugmentConfig)
TOPICS = ["weather", "stock", "movie", "music", "recipe", "flight", "hotel", "news", "bmi", "tax"]


def corpus(n: int = 60) -> list[Example]:
    out = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        tool = Tool(
            name=f"get_{topic}_info{i % 7}",
            description=topic.capitalize(),
            parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        )
        call = [ToolCall(name=tool.name, arguments={"city": "Paris"})] if i % 3 else []
        out.append(
            Example(
                id=f"c{i}",
                tools=[tool],
                messages=[Message(role="user", content=f"{topic} in Paris, request {i}")],
                target_calls=call,
            )
        )
    return out


def words(text: str) -> int:
    return len(text.split())


def test_mix_gives_equal_sizes_and_quotas() -> None:
    train = corpus()
    report = AugmentReport(seed=CFG.seed, train_size=len(train))
    generated = generate(train, CFG, words, 10_000, report)
    plain, augmented = mix(train, generated, CFG, report)
    assert len(plain) == len(augmented) == len(train)
    assert sorted(e.id for e in plain) == sorted(e.id for e in train)
    n_aug = round(len(train) * CFG.mix.augmented_fraction)
    assert sum(report.used[a] for a in AUGMENTATIONS) == n_aug
    assert report.used["original"] == len(train) - n_aug
    suffixes = {a: sum(e.id.endswith(f"-{a}") for e in augmented) for a in AUGMENTATIONS}
    assert suffixes == {a: report.used[a] for a in AUGMENTATIONS}


def test_too_long_augmentations_are_dropped() -> None:
    train = corpus(30)
    report = AugmentReport(seed=0, train_size=len(train))
    generated = generate(train, CFG, words, max_tokens=12, report=report)
    assert report.too_long["distractor"] > 0
    assert all(words(" ".join(t.name for t in e.tools)) < 12 for e in generated["distractor"])


def test_mix_fails_loudly_when_a_type_runs_short() -> None:
    train = corpus(30)
    report = AugmentReport(seed=0, train_size=len(train))
    generated = generate(train, CFG, words, 10_000, report)
    generated["values"] = []
    with pytest.raises(ValueError, match="values"):
        mix(train, generated, CFG, report)


def test_main_writes_both_sets_and_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    train_path = tmp_path / "train.jsonl"
    write_jsonl(train_path, corpus())
    text = (ROOT / "configs" / "augment.yaml").read_text()
    text = text.replace("train_path: data/processed/train.jsonl", f"train_path: {train_path}")
    text = text.replace("out_dir: data/augmented", f"out_dir: {tmp_path / 'out'}")
    data_text = (ROOT / "configs" / "data.yaml").read_text()
    data_text = data_text.replace("processed_dir: data/processed", f"processed_dir: {tmp_path}")
    (tmp_path / "data.yaml").write_text(data_text)
    (tmp_path / "split_assignment.json").write_text('{"get_secret_tool": "test"}')
    text = text.replace("data_config: configs/data.yaml", f"data_config: {tmp_path / 'data.yaml'}")
    cfg_path = tmp_path / "augment.yaml"
    cfg_path.write_text(text)
    monkeypatch.setattr(build, "load_token_counter", lambda cfg, d: words)

    build.main(["--config", str(cfg_path)])

    plain = read_jsonl(tmp_path / "out" / "train_plain.jsonl")
    augmented = read_jsonl(tmp_path / "out" / "train_augmented.jsonl")
    assert len(plain) == len(augmented) == 60
    report = json.loads((tmp_path / "out" / "augment_report.json").read_text())
    assert report["seed"] == CFG.seed and report["train_size"] == 60
    assert "| original |" in (tmp_path / "out" / "augment_report.md").read_text()


def test_main_refuses_non_train_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    text = (ROOT / "configs" / "augment.yaml").read_text()
    text = text.replace("data/processed/train.jsonl", "data/processed/dev.jsonl")
    cfg_path = tmp_path / "augment.yaml"
    cfg_path.write_text(text)
    with pytest.raises(ValueError, match="train split only"):
        build.main(["--config", str(cfg_path)])


def test_heldout_tools_are_loaded_and_rejected(tmp_path: Path) -> None:
    from toolsense.augment.build import HeldoutToolError, assert_no_heldout_tools, heldout_tool_keys

    path = tmp_path / "split_assignment.json"
    path.write_text('{"getorder": "train", "calculatetip": "dev", "getweather": "test"}')
    heldout = heldout_tool_keys(path)
    assert heldout == {"calculatetip", "getweather"}
    leaky = corpus(1)[0].model_copy(update={"tools": [Tool(name="calculateTip")]})
    with pytest.raises(HeldoutToolError):
        assert_no_heldout_tools([leaky], heldout)
    assert_no_heldout_tools(corpus(5), heldout)

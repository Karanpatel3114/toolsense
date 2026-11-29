import json
from pathlib import Path

from toolsense.config import load_config
from toolsense.dpo.config import DPOConfig
from toolsense.dpo.pairs import build_pairs, report
from toolsense.dpo.train import read_pairs, total_steps
from toolsense.eval_config import EvalConfig
from toolsense.evaluate import Prediction
from toolsense.schema import Example, Message, Tool, ToolCall

ROOT = Path(__file__).parents[1]
TOOL = Tool(name="get_weather", parameters={"type": "object", "properties": {"city": {}}})


def example(i: int, call: bool = True) -> Example:
    calls = [ToolCall(name="get_weather", arguments={"city": "Paris"})] if call else []
    return Example(
        id=f"e{i}",
        tools=[TOOL],
        messages=[Message(role="user", content=f"request {i}")],
        target_calls=calls,
    )


def test_pairs_keep_only_wrong_answers_with_gold_as_chosen(tmp_path: Path) -> None:
    exs = [example(0), example(1), example(2, call=False), example(3)]
    right = json.dumps([{"name": "get_weather", "arguments": {"city": "Paris"}}])
    wrong = json.dumps([{"name": "get_weather", "arguments": {"city": "Rome"}}])
    preds = {
        "e0": Prediction(id="e0", output=right),
        "e1": Prediction(id="e1", output=wrong),
        "e2": Prediction(id="e2", output=right),  # a missed refusal
        "e3": Prediction(id="e3", error="RuntimeError: oom"),
    }
    pairs, counts = build_pairs(exs, preds)
    assert [p["id"] for p in pairs] == ["e1", "e2"]
    assert pairs[0]["chosen"][0]["content"] == right
    assert pairs[0]["rejected"][0]["content"] == wrong
    assert pairs[1]["chosen"][0]["content"] == "[]" and pairs[1]["error_type"] == "missed_refusal"
    assert counts["correct"] == 1 and sum(counts.values()) == 4
    assert "| missed_refusal | 1 | 1 |" in report(pairs, counts)

    file = tmp_path / "pairs.jsonl"
    file.write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    assert set(read_pairs(file)[0]) == {"prompt", "chosen", "rejected"}


def test_config_and_steps() -> None:
    cfg = load_config(ROOT / "configs" / "dpo.yaml", DPOConfig)
    ecfg = load_config(ROOT / cfg.eval_config, EvalConfig)
    assert ecfg.models[cfg.sft_model].adapter
    assert cfg.train_data.filename == "train_plain.jsonl"  # prompts from train, never dev/test
    assert total_steps(400, 2, 8, 1) == 25 and total_steps(1, 2, 8, 1) == 1

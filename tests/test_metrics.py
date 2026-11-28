from pathlib import Path

import pytest

from toolsense.config import StrictModel, load_config
from toolsense.metrics import (
    BootstrapConfig,
    ExampleScore,
    aggregate,
    calls_match,
    score_example,
)
from toolsense.parsing import parse_output
from toolsense.schema import Example, Message, Tool, ToolCall

ROOT = Path(__file__).resolve().parents[1]
CFG = BootstrapConfig(resamples=300, confidence=0.95, seed=1)
TOOLS = [Tool(name="get_order"), Tool(name="get_time")]


class _Eval(StrictModel):
    bootstrap: BootstrapConfig


def gold(i: int, calls: list[ToolCall]) -> Example:
    return Example(
        id=f"g{i}", tools=TOOLS, messages=[Message(role="user", content="q")], target_calls=calls
    )


ORDER = [ToolCall(name="get_order", arguments={"id": 5, "tags": ["a"]})]


def test_eval_config_loads() -> None:
    assert load_config(ROOT / "configs" / "eval.yaml", _Eval).bootstrap.confidence == 0.95


def test_calls_match_ignores_order_and_int_float() -> None:
    a = [ToolCall(name="f", arguments={"x": 5, "y": {"b": 1, "a": 2}}), ToolCall(name="g")]
    b = [ToolCall(name="g"), ToolCall(name="f", arguments={"y": {"a": 2.0, "b": 1}, "x": 5.0})]
    assert calls_match(a, b)
    assert not calls_match(a, b[:1])
    assert not calls_match(
        [ToolCall(name="f", arguments={"x": "5"})], [ToolCall(name="f", arguments={"x": 5})]
    )
    assert not calls_match(
        [ToolCall(name="f", arguments={"x": True})], [ToolCall(name="f", arguments={"x": 1})]
    )


def test_score_example_cases() -> None:
    right = score_example(
        gold(0, ORDER),
        parse_output('[{"name": "get_order", "arguments": {"id": 5.0, "tags": ["a"]}}]', TOOLS),
    )
    assert right.exact_match and right.valid_json and not right.predicted_refusal
    invalid = score_example(gold(1, []), parse_output("no tool fits", TOOLS))
    assert not invalid.exact_match and not invalid.predicted_refusal and not invalid.valid_json
    refused = score_example(gold(2, []), parse_output("[]", TOOLS))
    assert refused.exact_match and refused.predicted_refusal
    hallucinated = score_example(gold(3, ORDER), parse_output('[{"name": "get_weather"}]', TOOLS))
    assert hallucinated.unknown_calls == 1 and not hallucinated.exact_match


def score(
    i: int, refusal: bool, em: bool, valid: bool = True, calls: int = 1, unknown: int = 0
) -> ExampleScore:
    return ExampleScore(
        id=str(i),
        gold_is_refusal=refusal,
        valid_json=valid,
        exact_match=em,
        predicted_refusal=valid and calls == 0,
        predicted_calls=calls,
        unknown_calls=unknown,
    )


def test_aggregate_values_and_counts() -> None:
    scores = [
        score(0, refusal=False, em=True),
        score(1, refusal=False, em=False, calls=1, unknown=1),
        score(2, refusal=False, em=False, calls=0),  # false refusal
        score(3, refusal=True, em=True, calls=0),
        score(4, refusal=True, em=False, valid=False, calls=0),  # invalid counts as wrong
    ]
    m = aggregate(scores, CFG)
    assert m["exact_match"].value == pytest.approx(2 / 5) and m["exact_match"].n == 5
    assert m["exact_match_calls"].value == pytest.approx(1 / 3) and m["exact_match_calls"].n == 3
    assert m["refusal_accuracy"].value == pytest.approx(1 / 2) and m["refusal_accuracy"].n == 2
    assert m["false_refusal_rate"].value == pytest.approx(1 / 3)
    assert m["valid_json"].value == pytest.approx(4 / 5)
    assert m["hallucinated_name_rate"].value == pytest.approx(1 / 2)


def test_confidence_interval_brackets_value_and_shrinks_with_n() -> None:
    small = [score(i, False, em=i % 2 == 0) for i in range(20)]
    large = [score(i, False, em=i % 2 == 0) for i in range(2000)]
    ms, ml = aggregate(small, CFG)["exact_match"], aggregate(large, CFG)["exact_match"]
    assert ms.low <= ms.value <= ms.high
    assert (ml.high - ml.low) < (ms.high - ms.low)
    assert ml.high - ml.low < 0.06


def test_bootstrap_is_deterministic() -> None:
    scores = [score(i, False, em=i % 3 == 0) for i in range(50)]
    assert aggregate(scores, CFG) == aggregate(scores, CFG)


def test_metrics_without_examples_are_left_out() -> None:
    m = aggregate([score(0, refusal=False, em=True)], CFG)
    assert "refusal_accuracy" not in m and "exact_match" in m

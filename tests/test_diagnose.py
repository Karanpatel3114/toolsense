import json

from toolsense.diagnose import corruption_report, longest_call_examples, mixed_examples
from toolsense.schema import Example, Message, Tool, ToolCall

TOOL = Tool(
    name="search_events",
    parameters={"type": "object", "properties": {"start_location": {"type": "string"}}},
)


def example(i: int, message: str, call: bool = True) -> Example:
    calls = [ToolCall(name="search_events", arguments={"start_location": "NY"})] if call else []
    return Example(
        id=f"e{i}",
        tools=[TOOL],
        messages=[Message(role="user", content=message)],
        target_calls=calls,
    )


def test_longest_call_examples_skips_refusals_and_sorts_by_length() -> None:
    exs = [example(0, "short"), example(1, "a much longer request"), example(2, "x" * 99, False)]
    assert [e.id for e in longest_call_examples(exs, 2)] == ["e1", "e0"]


def test_corruption_report_counts_garbled_names_and_keys() -> None:
    exs = [example(i, "find events") for i in range(4)]
    outputs = [
        json.dumps([{"name": "search_events", "arguments": {"start_location": "NY"}}]),
        json.dumps([{"name": "search_ events", "arguments": {"start_location": "NY"}}]),
        json.dumps([{"name": "search_events", "arguments": {"start_ location": "NY"}}]),
        "not json",
    ]
    report = corruption_report(exs, outputs)
    assert report == {
        "examples": 4,
        "valid_json": 3,
        "exact_match": 1,
        "calls": 3,
        "unknown_name_calls": 1,
        "unknown_key_calls": 1,
        "refusal_examples": 0,
        "correct_refusals": 0,
    }


def test_mixed_examples_takes_half_refusals_half_calls_in_order() -> None:
    exs = [example(0, "a"), example(1, "b", False), example(2, "c"), example(3, "d", False)]
    assert [e.id for e in mixed_examples(exs, 4)] == ["e1", "e3", "e0", "e2"]
    report = corruption_report([exs[1]], ["[]"])
    assert (report["refusal_examples"], report["correct_refusals"]) == (1, 1)

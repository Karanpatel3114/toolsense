import pytest

from toolsense.parsing import parse_output, strip_wrapping
from toolsense.prompting import target_text
from toolsense.schema import Tool, ToolCall

TOOLS = [
    Tool(
        name="get_order",
        parameters={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    ),
    Tool(name="get_time"),
]


def test_valid_single_call() -> None:
    r = parse_output('[{"name": "get_order", "arguments": {"order_id": "A1"}}]', TOOLS)
    assert r.ok and r.valid_json
    assert r.calls == [ToolCall(name="get_order", arguments={"order_id": "A1"})]


def test_refusal_is_valid_empty_list() -> None:
    r = parse_output(" [] \n", TOOLS)
    assert r.ok and r.calls == []


def test_round_trip_with_target_text() -> None:
    calls = [ToolCall(name="get_order", arguments={"order_id": "日本"}), ToolCall(name="get_time")]
    assert parse_output(target_text(calls), TOOLS).calls == calls


def test_missing_arguments_default_to_empty() -> None:
    assert parse_output('[{"name": "get_time"}]', TOOLS).calls == [ToolCall(name="get_time")]


@pytest.mark.parametrize(
    "fenced",
    [
        '```json\n[{"name": "get_time", "arguments": {}}]\n```',
        '```\n[{"name": "get_time", "arguments": {}}]```',
        '  ```JSON [{"name": "get_time", "arguments": {}}] ```  ',
    ],
)
def test_one_code_fence_is_tolerated(fenced: str) -> None:
    assert parse_output(fenced, TOOLS).ok


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "I will call get_time.",
        '[{"name": "get_time", "arguments": {}}] Done!',
        'Sure! [{"name": "get_time", "arguments": {}}]',
        '{"name": "get_time", "arguments": {}}',
        '[{"name": "get_time", "arguments": "{}"}]',
        '[{"function": "get_time"}]',
        '[{"name": "get_time", "arguments": {}, "id": 1}]',
        '[{"name": 5, "arguments": {}}]',
        '["get_time"]',
        '[{"name": "get_order", "arguments": {"order_id": NaN}}]',
        '[{"name": "get_time", "name": "get_order", "arguments": {}}]',
        "<|tool_call|>get_time()<|/tool_call|>",
        "```json\n```json\n[]\n```\n```",
    ],
)
def test_anything_else_is_invalid(bad: str) -> None:
    r = parse_output(bad, TOOLS)
    assert not r.valid_json and not r.ok
    assert r.calls == [] and r.error


def test_unknown_function_is_reported_as_hallucinated() -> None:
    r = parse_output('[{"name": "get_weather", "arguments": {}}]', TOOLS)
    assert r.valid_json and not r.ok
    assert r.unknown_names == ["get_weather"]


def test_schema_violations_are_reported() -> None:
    r = parse_output('[{"name": "get_order", "arguments": {"order_id": 7}}]', TOOLS)
    assert r.valid_json and not r.ok
    assert r.schema_errors and r.schema_errors[0].startswith("get_order:")
    missing = parse_output('[{"name": "get_order", "arguments": {}}]', TOOLS)
    assert "required" in missing.schema_errors[0]


def test_strip_wrapping() -> None:
    assert strip_wrapping("```json\n[]\n```") == "[]"
    assert strip_wrapping("  []  ") == "[]"

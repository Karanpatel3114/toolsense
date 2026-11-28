import json
from pathlib import Path

from toolsense.data.build import read_jsonl, write_filter_outputs
from toolsense.data.filter import REASONS, content_problem, filter_records
from toolsense.data.load import RawRecord, read_raw
from toolsense.schema import Example, Message, Tool, ToolCall

FIXTURE = Path(__file__).parent / "fixtures" / "glaive_sample.json"
PREFIX = "SYSTEM: You are a helpful assistant with access to the following functions. Use them -\n"
ORDER_TOOL = Tool(
    name="get_order",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
)


def words(text: str) -> int:
    return len(text.split())


def example(tools: list[Tool], calls: list[ToolCall]) -> Example:
    return Example(
        id="x", tools=tools, messages=[Message(role="user", content="hi")], target_calls=calls
    )


def call_record(args: str, name: str = "get_order") -> RawRecord:
    tool = json.dumps(ORDER_TOOL.model_dump())
    return RawRecord(
        system=PREFIX + tool,
        chat=f"USER: Where is order A1?\n\n\nASSISTANT: <functioncall> "
        f'{{"name": "{name}", "arguments": \'{args}\'}} <|endoftext|>',
    )


def test_fixture_keeps_valid_examples_and_drops_no_tools() -> None:
    kept, report = filter_records(read_raw(FIXTURE), words, max_tokens=1000)
    assert report.total == 4
    assert report.kept == 3
    assert report.kept_with_calls == 2
    assert report.dropped["no_tools"] == 1
    assert all(ex.tools for ex in kept)


def test_unknown_function_is_dropped() -> None:
    _, report = filter_records([call_record('{"order_id": "A1"}', name="get_ordr")], words, 1000)
    assert report.dropped["unknown_function"] == 1


def test_schema_violations_are_dropped() -> None:
    records = [call_record('{"order_id": 5}'), call_record("{}")]
    _, report = filter_records(records, words, 1000)
    assert report.dropped["schema_violation"] == 2
    assert report.kept == 0


def test_duplicates_keep_first_copy_only() -> None:
    rec = call_record('{"order_id": "A1"}')
    kept, report = filter_records([rec, rec, rec], words, 1000)
    assert [ex.id for ex in kept] == ["glaive-000000"]
    assert report.dropped["duplicate"] == 2


def test_too_long_examples_are_dropped() -> None:
    _, report = filter_records([call_record('{"order_id": "A1"}')], words, max_tokens=3)
    assert report.dropped["too_long"] == 1


def test_conversion_failures_are_counted() -> None:
    bad = RawRecord(system=PREFIX + '{"name": "f", "parameters": {', chat="USER: hi")
    _, report = filter_records([bad], words, 1000)
    assert report.dropped["unparseable_tools"] == 1


def test_duplicate_tool_names_and_invalid_schema() -> None:
    assert content_problem(example([ORDER_TOOL, ORDER_TOOL], [])) == "duplicate_tool_names"
    broken = Tool(name="f", parameters={"type": "not-a-type"})
    assert content_problem(example([broken], [])) == "invalid_tool_schema"


def test_refusal_with_tools_is_valid() -> None:
    assert content_problem(example([ORDER_TOOL], [])) is None


def test_report_counts_add_up_and_list_every_reason() -> None:
    records = [call_record('{"order_id": "A1"}')] * 2 + [call_record('{"order_id": 1}')]
    _, report = filter_records(records, words, 1000)
    data = report.to_dict()
    assert set(data["dropped"]) == set(REASONS)
    assert data["kept"] + sum(data["dropped"].values()) == data["total"]
    assert "| duplicate | 1 |" in report.to_markdown()


def test_write_outputs_round_trip(tmp_path: Path) -> None:
    kept, report = filter_records(read_raw(FIXTURE), words, 1000)
    write_filter_outputs(tmp_path, kept, report)
    assert read_jsonl(tmp_path / "filtered.jsonl") == kept
    assert json.loads((tmp_path / "filter_report.json").read_text())["kept"] == 3
    assert (tmp_path / "filter_report.md").read_text().startswith("# Filter report")


def test_non_finite_numbers_are_dropped() -> None:
    _, report = filter_records([call_record('{"order_id": Infinity}')], words, 1000)
    assert report.dropped["non_finite_number"] == 1
    nan_call = example([ORDER_TOOL], [ToolCall(name="get_order", arguments={"x": [float("nan")]})])
    assert content_problem(nan_call) == "non_finite_number"

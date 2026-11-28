from pathlib import Path

import pytest

from toolsense.data.convert import (
    ConversionError,
    convert_record,
    parse_call,
    parse_tools,
    split_turns,
)
from toolsense.data.load import RawRecord, read_raw
from toolsense.schema import ToolCall

FIXTURE = Path(__file__).parent / "fixtures" / "glaive_sample.json"
PREFIX = "SYSTEM: You are a helpful assistant with access to the following functions. Use them -\n"


@pytest.fixture(scope="module")
def records() -> list[RawRecord]:
    return read_raw(FIXTURE)


def test_call_with_quoted_arguments(records: list[RawRecord]) -> None:
    ex = convert_record(records[0], "glaive-000000")
    assert [t.name for t in ex.tools] == ["get_order"]
    assert ex.messages[0].role == "user"
    assert ex.messages[0].content == "Where is my order A123?"
    assert ex.target_calls == [ToolCall(name="get_order", arguments={"order_id": "A123"})]


def test_text_reply_becomes_empty_target(records: list[RawRecord]) -> None:
    ex = convert_record(records[1], "glaive-000001")
    assert ex.target_calls == []
    assert len(ex.tools) == 1


def test_no_tools_system_gives_empty_tool_list(records: list[RawRecord]) -> None:
    assert convert_record(records[2], "glaive-000002").tools == []


def test_two_tools_and_plain_json_arguments(records: list[RawRecord]) -> None:
    ex = convert_record(records[3], "glaive-000003")
    assert [t.name for t in ex.tools] == ["get_weather", "get_random_quote"]
    assert ex.target_calls == [ToolCall(name="get_random_quote", arguments={})]


def test_only_first_turn_is_used(records: list[RawRecord]) -> None:
    ex = convert_record(records[0], "x")
    assert len(ex.messages) == 1
    assert len(ex.target_calls) == 1


def test_call_after_text_preamble_is_the_target() -> None:
    # Glaive often says "Sure, let me check" in one turn and calls in the next (D-033).
    rec = RawRecord(
        system=PREFIX + '{"name": "get_flight_status", "parameters": {}}',
        chat="USER: Status of BA 283?\n\n\nASSISTANT: Sure, let me check. <|endoftext|>\n\n\n"
        'ASSISTANT: <functioncall> {"name": "get_flight_status", '
        '"arguments": \'{"flight": "BA 283"}\'} <|endoftext|>\n\n\n'
        "FUNCTION RESPONSE: {}",
    )
    ex = convert_record(rec, "x")
    assert ex.target_calls == [ToolCall(name="get_flight_status", arguments={"flight": "BA 283"})]


def test_call_after_the_user_speaks_again_is_not_the_target() -> None:
    rec = RawRecord(
        system=PREFIX + '{"name": "get_flight_status", "parameters": {}}',
        chat="USER: Flight status?\n\n\nASSISTANT: Which flight? <|endoftext|>\n\n\n"
        'USER: BA 283\n\n\nASSISTANT: <functioncall> {"name": "get_flight_status", '
        '"arguments": {}} <|endoftext|>',
    )
    assert convert_record(rec, "x").target_calls == []


def test_split_turns_strips_end_tokens() -> None:
    turns = split_turns("USER: hi\n\n\nASSISTANT: hello <|endoftext|>\n\n\n")
    assert turns == [("USER", "hi"), ("ASSISTANT", "hello")]


def test_unicode_survives_conversion() -> None:
    rec = RawRecord(
        system=PREFIX + '{"name": "translate", "parameters": {"type": "object", "properties": {}}}',
        chat="USER: Traduis «café» en 日本語\n\n\nASSISTANT: <functioncall> "
        '{"name": "translate", "arguments": \'{"text": "café"}\'} <|endoftext|>',
    )
    ex = convert_record(rec, "u")
    assert "日本語" in ex.messages[0].content
    assert ex.target_calls[0].arguments == {"text": "café"}


def test_escaped_apostrophe_in_quoted_arguments() -> None:
    call = parse_call(
        '<functioncall> {"name": "add_song", "arguments": \'{"playlist": "Queen\\\'s Hits"}\'}'
    )
    assert call.arguments == {"playlist": "Queen's Hits"}


@pytest.mark.parametrize(
    "body",
    [
        "<functioncall> not json at all",
        '<functioncall> {"name": "f", "arguments": \'{bad json}\'}',
        '<functioncall> {"name": 3, "arguments": {}}',
        '<functioncall> {"name": "f", "arguments": [1, 2]}',
    ],
)
def test_bad_calls_raise_with_reason(body: str) -> None:
    with pytest.raises(ConversionError) as err:
        parse_call(body)
    assert err.value.reason == "unparseable_call"


def test_bad_tool_json_raises_with_reason() -> None:
    with pytest.raises(ConversionError) as err:
        parse_tools(PREFIX + '{"name": "f", "parameters": {')
    assert err.value.reason == "unparseable_tools"


def test_tool_without_name_raises() -> None:
    with pytest.raises(ConversionError):
        parse_tools(PREFIX + '{"description": "nameless"}')


def test_missing_assistant_turn_raises() -> None:
    rec = RawRecord(system=PREFIX + '{"name": "f"}', chat="USER: hello")
    with pytest.raises(ConversionError) as err:
        convert_record(rec, "x")
    assert err.value.reason == "no_assistant_turn"


def test_missing_user_turn_raises() -> None:
    rec = RawRecord(system=PREFIX + '{"name": "f"}', chat="ASSISTANT: hello")
    with pytest.raises(ConversionError) as err:
        convert_record(rec, "x")
    assert err.value.reason == "no_user_turn"

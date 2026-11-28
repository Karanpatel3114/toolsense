"""Convert raw Glaive conversations into the unified example format.

Glaive stores tools as JSON objects pasted after a fixed system sentence, and the
conversation as text turns (``USER:``, ``ASSISTANT:``, ``FUNCTION RESPONSE:``).
A call looks like ``<functioncall> {"name": "f", "arguments": '{"x": 1}'}``, where
the arguments are usually a JSON string in single quotes, sometimes a plain object.

ToolSense is single-turn (D-019): each conversation becomes one example made of
its first user message, and the target is what the assistant did next, across
consecutive assistant turns: one call, or ``[]`` if it only answered in text (a refusal
or a clarifying question).
"""

import json
import re
from typing import Any

from pydantic import ValidationError

from toolsense.data.load import RawRecord
from toolsense.schema import Example, Message, Tool, ToolCall

NO_TOOLS_MARKER = "no access to external functions"
END_OF_TURN = "<|endoftext|>"
CALL_TAG = "<functioncall>"

_TURN_RE = re.compile(r"^(USER|ASSISTANT|FUNCTION RESPONSE):", re.MULTILINE)
_QUOTED_ARGS_RE = re.compile(
    r'^\{\s*"name"\s*:\s*"(?P<name>[^"]+)"\s*,\s*"arguments"\s*:\s*\'(?P<args>.*)\'\s*\}$',
    re.DOTALL,
)


class ConversionError(ValueError):
    """A record that cannot be converted. ``reason`` is a short code for the report."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def parse_tools(system: str) -> list[Tool]:
    """Parse the tool JSON objects that follow the system sentence."""
    if NO_TOOLS_MARKER in system:
        return []
    start = system.find("{")
    if start < 0:
        raise ConversionError("unparseable_tools", "no JSON object in system prompt")
    text = system[start:]
    decoder = json.JSONDecoder()
    tools: list[Tool] = []
    pos = 0
    while True:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text):
            break
        try:
            obj, pos = decoder.raw_decode(text, pos)
            tools.append(Tool.model_validate(obj))
        except (json.JSONDecodeError, ValidationError) as e:
            raise ConversionError("unparseable_tools", str(e)[:200]) from e
    return tools


def split_turns(chat: str) -> list[tuple[str, str]]:
    """Split a chat into ``(role, text)`` turns, with end-of-turn tokens removed."""
    marks = list(_TURN_RE.finditer(chat))
    turns = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(chat)
        text = chat[m.end() : end].replace(END_OF_TURN, "").strip()
        turns.append((m.group(1), text))
    return turns


def parse_call(text: str) -> ToolCall:
    """Parse the JSON after ``<functioncall>`` into a :class:`ToolCall`."""
    body = text.split(CALL_TAG, 1)[1].strip()
    name: Any
    args: Any
    try:
        obj = json.loads(body)
        name, args = obj.get("name"), obj.get("arguments", {})
    except (json.JSONDecodeError, AttributeError):
        m = _QUOTED_ARGS_RE.match(body)
        if m is None:
            raise ConversionError("unparseable_call", body[:200]) from None
        # Inside the single-quoted string, Glaive escapes apostrophes as \' (not valid JSON).
        name, args = m.group("name"), m.group("args").replace("\\'", "'")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as e:
            raise ConversionError("unparseable_call", f"arguments: {args[:200]}") from e
    if not isinstance(name, str) or not isinstance(args, dict):
        raise ConversionError("unparseable_call", body[:200])
    return ToolCall(name=name, arguments=args)


def convert_record(record: RawRecord, example_id: str) -> Example:
    """Convert one raw conversation into a single-turn :class:`Example`."""
    tools = parse_tools(record.system)
    turns = split_turns(record.chat)
    if not turns or turns[0][0] != "USER" or not turns[0][1]:
        raise ConversionError("no_user_turn")
    if len(turns) < 2 or turns[1][0] != "ASSISTANT":
        raise ConversionError("no_assistant_turn")
    # The target is everything the assistant says before the user or a function speaks.
    # Glaive often splits one reply into two turns ("Sure, let me check." then the
    # <functioncall>), so a call in any of those consecutive turns is the target.
    replies = []
    for role, text in turns[1:]:
        if role != "ASSISTANT":
            break
        replies.append(text)
    call = next((r for r in replies if CALL_TAG in r), None)
    target = [parse_call(call)] if call is not None else []
    return Example(
        id=example_id,
        tools=tools,
        messages=[Message(role="user", content=turns[0][1])],
        target_calls=target,
    )

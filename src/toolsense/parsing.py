"""The only parser of model output (D-004, D-025).

The answer must be a JSON array of calls, ``[{"name": "f", "arguments": {...}}]``, or
``[]``. Surrounding whitespace and one Markdown code fence (```json ... ```) are
tolerated, because many models add them; anything else (extra text, a single object,
extra keys, NaN, duplicate keys) makes the output invalid, and invalid outputs count
as wrong in every metric.
"""

import json
import re
from collections.abc import Sequence
from typing import Any

from jsonschema import Draft7Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field

from toolsense.schema import Tool, ToolCall

_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*\n?(?P<body>.*?)\n?\s*```$", re.DOTALL)
_CALL_KEYS = {"name", "arguments"}


class ParseResult(BaseModel):
    """What the parser found in one model output."""

    model_config = ConfigDict(frozen=True)

    raw: str
    valid_json: bool
    calls: list[ToolCall] = Field(default_factory=list)
    error: str | None = None
    unknown_names: list[str] = Field(default_factory=list)
    schema_errors: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Valid structure, every name in the tool list, every argument set schema-valid."""
        return self.valid_json and not self.unknown_names and not self.schema_errors


class _StrictJSONError(ValueError):
    pass


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _StrictJSONError("duplicate key in object")
    return dict(pairs)


def _reject_constant(name: str) -> Any:
    raise _StrictJSONError(f"non-standard JSON constant {name}")


def strip_wrapping(text: str) -> str:
    """Remove surrounding whitespace and one surrounding Markdown code fence."""
    text = text.strip()
    match = _FENCE_RE.match(text)
    return match.group("body").strip() if match else text


def _to_calls(data: Any) -> list[ToolCall]:
    if not isinstance(data, list):
        raise _StrictJSONError("top level is not a JSON array")
    calls = []
    for item in data:
        if not isinstance(item, dict) or "name" not in item or not set(item) <= _CALL_KEYS:
            raise _StrictJSONError(f"call must be an object with name and arguments: {item!r:.80}")
        name, arguments = item["name"], item.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise _StrictJSONError("name must be a string and arguments an object")
        calls.append(ToolCall(name=name, arguments=arguments))
    return calls


def _schema_error(call: ToolCall, tool: Tool) -> str | None:
    try:
        validator = Draft7Validator(tool.parameters)
        error = next(iter(validator.iter_errors(call.arguments)), None)
    except SchemaError as e:
        return f"{call.name}: invalid tool schema ({e.message})"
    return None if error is None else f"{call.name}: {error.message}"


def parse_output(text: str, tools: Sequence[Tool]) -> ParseResult:
    """Parse one model output and check it against the request's tools."""
    try:
        data = json.loads(
            strip_wrapping(text),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
        calls = _to_calls(data)
    except (json.JSONDecodeError, _StrictJSONError) as e:
        return ParseResult(raw=text, valid_json=False, error=str(e)[:200])
    by_name = {t.name: t for t in tools}
    unknown = [c.name for c in calls if c.name not in by_name]
    schema_errors = [
        err
        for c in calls
        if c.name in by_name and (err := _schema_error(c, by_name[c.name])) is not None
    ]
    return ParseResult(
        raw=text, valid_json=True, calls=calls, unknown_names=unknown, schema_errors=schema_errors
    )

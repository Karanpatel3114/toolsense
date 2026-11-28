"""Filter converted examples and count every drop by reason.

An example is kept only if its tools parse, it has at least one tool, every target
call names a tool in its list, the arguments satisfy that tool's JSON schema, it is
not an exact duplicate, and it fits the token limit.
"""

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft7Validator
from jsonschema.exceptions import SchemaError

from toolsense.data.convert import ConversionError, convert_record
from toolsense.data.load import RawRecord
from toolsense.schema import Example

TokenCounter = Callable[[str], int]

# Report order: conversion failures first, then content checks, then duplicates and length.
REASONS = (
    "unparseable_tools",
    "unparseable_call",
    "no_user_turn",
    "no_assistant_turn",
    "no_tools",
    "duplicate_tool_names",
    "non_finite_number",
    "invalid_tool_schema",
    "unknown_function",
    "schema_violation",
    "duplicate",
    "too_long",
)


@dataclass
class FilterReport:
    total: int = 0
    kept: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    kept_with_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "kept": self.kept,
            "kept_with_calls": self.kept_with_calls,
            "kept_without_calls": self.kept - self.kept_with_calls,
            "dropped": {r: self.dropped[r] for r in REASONS},
        }

    def to_markdown(self) -> str:
        lines = [
            "# Filter report",
            "",
            f"- Raw records: {self.total}",
            f"- Kept: {self.kept} ({self.kept_with_calls} with a call, "
            f"{self.kept - self.kept_with_calls} with `[]`)",
            f"- Dropped: {self.total - self.kept}",
            "",
            "| Reason | Dropped |",
            "|---|---|",
        ]
        lines += [f"| {r} | {self.dropped[r]} |" for r in REASONS]
        return "\n".join(lines) + "\n"


def example_text(ex: Example) -> str:
    """The text whose length is limited: tools, the user message and the target."""
    tools = json.dumps([t.model_dump() for t in ex.tools], ensure_ascii=False)
    calls = json.dumps([c.model_dump() for c in ex.target_calls], ensure_ascii=False)
    return "\n".join([tools, *(m.content for m in ex.messages), calls])


def dedup_key(ex: Example) -> str:
    """Canonical JSON of everything except the id."""
    return json.dumps(ex.model_dump(exclude={"id"}), sort_keys=True, ensure_ascii=False)


def has_non_finite(value: Any) -> bool:
    """True if a JSON-like value contains NaN or Infinity, which strict JSON can't store."""
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(has_non_finite(v) for v in value.values())
    if isinstance(value, list):
        return any(has_non_finite(v) for v in value)
    return False


def content_problem(ex: Example) -> str | None:
    """Return the reason an example is invalid, or None if its content is fine."""
    if not ex.tools:
        return "no_tools"
    names = [t.name for t in ex.tools]
    if len(set(names)) != len(names):
        return "duplicate_tool_names"
    if has_non_finite([t.parameters for t in ex.tools] + [c.arguments for c in ex.target_calls]):
        return "non_finite_number"
    validators: dict[str, Draft7Validator] = {}
    for tool in ex.tools:
        try:
            Draft7Validator.check_schema(tool.parameters)
        except SchemaError:
            return "invalid_tool_schema"
        validators[tool.name] = Draft7Validator(tool.parameters)
    for call in ex.target_calls:
        if call.name not in validators:
            return "unknown_function"
        if not validators[call.name].is_valid(call.arguments):
            return "schema_violation"
    return None


def filter_records(
    records: Iterable[RawRecord],
    count_tokens: TokenCounter,
    max_tokens: int,
    id_prefix: str = "glaive",
) -> tuple[list[Example], FilterReport]:
    """Convert and filter raw records, keeping the first copy of any duplicate."""
    report = FilterReport()
    kept: list[Example] = []
    seen: set[str] = set()
    for i, record in enumerate(records):
        report.total += 1
        try:
            ex = convert_record(record, f"{id_prefix}-{i:06d}")
        except ConversionError as e:
            report.dropped[e.reason] += 1
            continue
        reason = content_problem(ex)
        if reason is None:
            key = dedup_key(ex)
            if key in seen:
                reason = "duplicate"
            elif count_tokens(example_text(ex)) > max_tokens:
                reason = "too_long"
            else:
                seen.add(key)
        if reason is not None:
            report.dropped[reason] += 1
            continue
        kept.append(ex)
        report.kept += 1
        report.kept_with_calls += bool(ex.target_calls)
    return kept, report

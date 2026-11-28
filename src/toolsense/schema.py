"""Shared data models: tools, tool calls, messages and examples.

Every module (data, augment, prompting, parsing, metrics, serve) speaks this format,
described in docs/data.md under "Unified format".
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Tool(_Model):
    """A function the model may call, described by a JSON schema."""

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ToolCall(_Model):
    """One call: a function name and its arguments."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(_Model):
    role: Literal["user", "assistant"]
    content: str


class Example(_Model):
    """One training or evaluation example. ``target_calls == []`` means: call no tool."""

    id: str
    tools: list[Tool]
    messages: list[Message] = Field(min_length=1)
    target_calls: list[ToolCall]

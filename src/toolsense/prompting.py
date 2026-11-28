"""The one prompt format used for every model, in training and evaluation (D-004).

Tools go in the system message as a JSON list, the user message follows, and the
model must answer with a JSON array of calls (``[{"name": ..., "arguments": {...}}]``)
or ``[]``. Prompts are rendered with each model's own chat template; the tokenizer is
passed in, so this module never imports transformers.
"""

import json
from collections.abc import Sequence
from typing import Any, Protocol

from toolsense.schema import Example, Message, Tool, ToolCall

PROMPT_VERSION = "v1"

SYSTEM_TEMPLATE = (
    "You are a function-calling assistant. You can use these tools, given as a JSON list:\n"
    "{tools}\n\n"
    "Answer with only a JSON array of tool calls, for example "
    '[{{"name": "tool_name", "arguments": {{"parameter": "value"}}}}]. '
    "Use only tools from the list, with arguments that match their parameters. "
    "If no tool fits the request, or required details are missing, answer with []."
)

ChatMessage = dict[str, str]


class ChatTokenizer(Protocol):
    """The part of a Hugging Face tokenizer that renders chat prompts."""

    def apply_chat_template(self, conversation: list[ChatMessage], **kwargs: Any) -> Any: ...


def tools_json(tools: Sequence[Tool]) -> str:
    """Compact, deterministic JSON for the tool list."""
    return json.dumps([t.model_dump() for t in tools], ensure_ascii=False)


def system_message(tools: Sequence[Tool]) -> str:
    return SYSTEM_TEMPLATE.format(tools=tools_json(tools))


def target_text(calls: Sequence[ToolCall]) -> str:
    """The exact text the model should produce: a JSON array of calls, or ``[]``."""
    return json.dumps([c.model_dump() for c in calls], ensure_ascii=False)


def prompt_messages(tools: Sequence[Tool], messages: Sequence[Message]) -> list[ChatMessage]:
    """System message with the tools, then the conversation (one user turn in ToolSense)."""
    chat = [{"role": "system", "content": system_message(tools)}]
    chat += [{"role": m.role, "content": m.content} for m in messages]
    return chat


def example_messages(ex: Example) -> list[ChatMessage]:
    return prompt_messages(ex.tools, ex.messages)


def training_messages(ex: Example) -> list[ChatMessage]:
    """The prompt plus the gold answer as the assistant turn, for supervised fine-tuning."""
    return [*example_messages(ex), {"role": "assistant", "content": target_text(ex.target_calls)}]


def render_prompt(
    messages: list[ChatMessage],
    tokenizer: ChatTokenizer,
    template_kwargs: dict[str, Any] | None = None,
) -> str:
    """Render with the model's chat template, ending where the assistant's answer starts.

    ``template_kwargs`` carries model-specific switches, e.g. ``{"enable_thinking": False}``
    for Qwen3, set in the evaluation config rather than here.
    """
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **(template_kwargs or {})
    )
    if not isinstance(text, str):
        raise TypeError("apply_chat_template must return a string when tokenize=False")
    return text

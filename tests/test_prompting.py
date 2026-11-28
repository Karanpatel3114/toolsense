import json
from typing import Any

import pytest

from toolsense.prompting import (
    PROMPT_VERSION,
    ChatMessage,
    example_messages,
    render_prompt,
    system_message,
    target_text,
    training_messages,
)
from toolsense.schema import Example, Message, Tool, ToolCall

TOOL = Tool(
    name="get_order",
    description="Look up an order",
    parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
)
EX = Example(
    id="e1",
    tools=[TOOL],
    messages=[Message(role="user", content="Where is order A1? Ça va?")],
    target_calls=[ToolCall(name="get_order", arguments={"order_id": "A1"})],
)


class FakeTokenizer:
    """Renders messages like a simple chat template and records the kwargs it got."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def apply_chat_template(self, conversation: list[ChatMessage], **kwargs: Any) -> str:
        self.kwargs = kwargs
        body = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in conversation)
        return body + ("<|assistant|>" if kwargs.get("add_generation_prompt") else "")


def test_system_message_lists_tools_as_json() -> None:
    text = system_message([TOOL])
    tools = json.loads(text.split("\n")[1])
    assert tools == [TOOL.model_dump()]
    assert "answer with []" in text
    assert PROMPT_VERSION == "v1"


def test_example_messages_are_system_then_user() -> None:
    msgs = example_messages(EX)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"] == "Where is order A1? Ça va?"


def test_target_text_is_parseable_json_and_empty_list_for_refusals() -> None:
    assert json.loads(target_text(EX.target_calls)) == [
        {"name": "get_order", "arguments": {"order_id": "A1"}}
    ]
    assert target_text([]) == "[]"
    assert "é" in target_text([ToolCall(name="f", arguments={"x": "café"})])


def test_training_messages_end_with_gold_answer() -> None:
    msgs = training_messages(EX)
    assert msgs[-1] == {"role": "assistant", "content": target_text(EX.target_calls)}


def test_render_uses_generation_prompt_and_model_kwargs() -> None:
    tok = FakeTokenizer()
    text = render_prompt(example_messages(EX), tok, {"enable_thinking": False})
    assert text.startswith("<|system|>") and text.endswith("<|assistant|>")
    assert tok.kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }


def test_render_rejects_token_ids() -> None:
    class IdsTokenizer:
        def apply_chat_template(self, conversation: list[ChatMessage], **kwargs: Any) -> list[int]:
            return [1, 2, 3]

    with pytest.raises(TypeError):
        render_prompt(example_messages(EX), IdsTokenizer())


def test_prompt_is_identical_for_identical_input() -> None:
    assert example_messages(EX) == example_messages(EX.model_copy())

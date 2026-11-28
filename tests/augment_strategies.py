"""Hypothesis strategies that generate valid examples for augmentation property tests."""

from typing import Any

from hypothesis import strategies as st

from toolsense.schema import Example, Message, Tool, ToolCall

WORDS = [
    "get",
    "calculate",
    "search",
    "book",
    "send",
    "weather",
    "order",
    "location",
    "date",
    "amount",
    "name",
    "query",
    "user",
    "price",
    "text",
    "id",
    "city",
]
ident = st.lists(st.sampled_from(WORDS), min_size=1, max_size=3).map("_".join)
TYPES: dict[str, st.SearchStrategy[Any]] = {
    "string": st.text(min_size=1, max_size=12),
    "integer": st.integers(-1000, 100_000),
    "number": st.floats(-1e6, 1e6, allow_nan=False),
    "boolean": st.booleans(),
}


@st.composite
def tools_and_call(draw: st.DrawFn) -> Example:
    names = draw(st.lists(ident, min_size=1, max_size=4, unique=True))
    tools, values = [], {}
    for name in names:
        params = draw(st.lists(ident, min_size=0, max_size=4, unique=True))
        types = {p: draw(st.sampled_from(sorted(TYPES))) for p in params}
        required = [p for p in params if draw(st.booleans())]
        tools.append(
            Tool(
                name=name,
                description=draw(st.sampled_from(["", "Get the thing.", "Calculate a value"])),
                parameters={
                    "type": "object",
                    "properties": {p: {"type": t} for p, t in types.items()},
                    "required": required,
                },
            )
        )
        values[name] = {p: draw(TYPES[t]) for p, t in types.items()}
    calls = []
    if draw(st.booleans()):
        target = draw(st.sampled_from(names))
        calls = [ToolCall(name=target, arguments=values[target])]
    return Example(
        id=f"h{draw(st.integers(0, 10**6))}",
        tools=tools,
        messages=[Message(role="user", content="please help")],
        target_calls=calls,
    )

import pytest
from augment_strategies import tools_and_call
from hypothesis import given, settings
from pydantic import ValidationError

from toolsense.augment.config import DistractorConfig
from toolsense.augment.distractors import (
    DistractorPool,
    add_distractors,
    content_words,
    description_overlap,
)
from toolsense.data.split import tool_key
from toolsense.schema import Example, Message, Tool, ToolCall

CFG = DistractorConfig(min_added=2, max_added=2, max_description_overlap=0.5)


def tool(name: str, description: str = "") -> Tool:
    return Tool(name=name, description=description, parameters={"type": "object", "properties": {}})


def example(i: int, tools: list[Tool], call: bool = True) -> Example:
    return Example(
        id=f"t{i}",
        tools=tools,
        messages=[Message(role="user", content="price of AAPL?")],
        target_calls=[ToolCall(name=tools[0].name)] if call else [],
    )


POOL_TOOLS = [
    tool("get_stock_price", "Get the current stock price"),
    tool("get_stock_news", "Latest headlines about a company"),
    tool("get_stock_quote", "Get the current stock price"),  # near-duplicate description
    tool("fetch_stock_price", "Retrieve share value"),  # same content words
    tool("convert_currency", "Convert an amount between currencies"),
    tool("play_music", "Play a song"),
]
POOL = DistractorPool([example(i, [t]) for i, t in enumerate(POOL_TOOLS)])


def test_content_words_drop_verbs() -> None:
    assert content_words("get_stock_price") == {"stock", "price"}
    assert content_words("calculateBMI") == {"bmi"}


def test_description_overlap() -> None:
    assert description_overlap("a b c", "a b c") == 1.0
    assert description_overlap("", "a") == 0.0


def test_lookalikes_exclude_near_duplicates() -> None:
    ex = example(0, [POOL_TOOLS[0]])
    lookalikes, _ = POOL.candidates(ex, max_overlap=0.5)
    names = {t.name for t in lookalikes}
    assert names == {"get_stock_news"}


def test_adds_lookalike_first_then_fills_and_keeps_target() -> None:
    ex = example(0, [POOL_TOOLS[0]])
    out = add_distractors(ex, POOL, CFG, seed=1)
    assert out is not None
    assert len(out.tools) == 3
    assert "get_stock_news" in {t.name for t in out.tools}
    assert out.target_calls == ex.target_calls
    assert out.id == "t0-distractor"
    assert not {"get_stock_quote", "fetch_stock_price"} & {t.name for t in out.tools}


def test_refusals_are_left_alone() -> None:
    assert add_distractors(example(0, [POOL_TOOLS[4]], call=False), POOL, CFG, seed=1) is None


def test_deterministic() -> None:
    ex = example(0, [POOL_TOOLS[0]])
    assert add_distractors(ex, POOL, CFG, 3) == add_distractors(ex, POOL, CFG, 3)


def test_config_rejects_min_above_max() -> None:
    with pytest.raises(ValidationError):
        DistractorConfig(min_added=3, max_added=1, max_description_overlap=0.5)


@settings(max_examples=120, deadline=None)
@given(ex=tools_and_call(), pool_ex=tools_and_call())
def test_distractors_never_become_targets(ex: Example, pool_ex: Example) -> None:
    out = add_distractors(ex, DistractorPool([pool_ex]), CFG, seed=11)
    if out is None:
        return
    assert out.target_calls == ex.target_calls
    original = {tool_key(t.name) for t in ex.tools}
    added = [t for t in out.tools if tool_key(t.name) not in original]
    assert len(out.tools) == len(ex.tools) + len(added)
    assert all(tool_key(c.name) in original for c in out.target_calls)


def test_same_subject_tools_are_not_distractors() -> None:
    pool = DistractorPool(
        [example(0, [tool("save_contact", "Store a person")]), example(1, [tool("search_news")])]
    )
    ex = example(2, [tool("create_contact", "Add a contact"), tool("get_news_headlines")])
    lookalikes, others = pool.candidates(ex, max_overlap=0.5)
    assert lookalikes == [] and others == []

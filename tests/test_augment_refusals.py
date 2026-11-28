from augment_strategies import tools_and_call
from hypothesis import given, settings

from toolsense.augment.config import RefusalConfig
from toolsense.augment.distractors import DistractorPool, content_words
from toolsense.augment.refusals import forms, make_refusal, request_words
from toolsense.schema import Example, Message, Tool, ToolCall

CFG = RefusalConfig(min_tools=2, max_tools=2, max_description_overlap=0.3)


def tool(name: str, description: str = "") -> Tool:
    return Tool(name=name, description=description, parameters={"type": "object", "properties": {}})


def example(i: int, tools: list[Tool], message: str, call: bool = True) -> Example:
    return Example(
        id=f"r{i}",
        tools=tools,
        messages=[Message(role="user", content=message)],
        target_calls=[ToolCall(name=tools[0].name)] if call else [],
    )


POOL = DistractorPool(
    [
        example(i, [t], "x")
        for i, t in enumerate(
            [
                tool("get_movie_details", "Details about a movie"),
                tool("search_movies", "Find movies"),
                tool("convert_currency", "Convert money"),
                tool("play_music", "Play a song"),
                tool("calculate_bmi", "Body mass index"),
                tool("get_weather", "Weather in a city"),
            ]
        )
    ]
)


def test_plural_forms_match_singulars() -> None:
    assert {"movie", "city", "class", "box"} <= forms(["movies", "cities", "class", "boxes"])
    assert "clas" not in forms(["class"])


def test_refusal_uses_only_unrelated_tools() -> None:
    ex = example(
        0, [tool("get_movie_details", "Details about a movie")], "Tell me about the movie Inception"
    )
    out = make_refusal(ex, POOL, CFG, seed=1)
    assert out is not None
    assert out.target_calls == []
    assert out.messages == ex.messages
    names = {t.name for t in out.tools}
    assert len(names) == 2
    assert not names & {"get_movie_details", "search_movies"}


def test_request_words_block_tools_mentioned_in_the_request() -> None:
    ex = example(
        1, [tool("play_music", "Play a song")], "What's the weather and convert 5 currency units"
    )
    out = make_refusal(
        ex, POOL, RefusalConfig(min_tools=1, max_tools=1, max_description_overlap=0.3), 2
    )
    assert out is not None
    assert out.tools[0].name in {"get_movie_details", "search_movies", "calculate_bmi"}


def test_not_enough_candidates_returns_none() -> None:
    ex = example(2, [tool("get_weather")], "weather movie music currency bmi")
    assert make_refusal(ex, POOL, CFG, seed=1) is None


def test_existing_refusals_are_not_seeds() -> None:
    ex = example(3, [tool("get_weather")], "order a pizza", call=False)
    assert make_refusal(ex, POOL, CFG, seed=1) is None


@settings(max_examples=120, deadline=None)
@given(ex=tools_and_call(), pool_ex=tools_and_call())
def test_refusal_tools_never_share_subject_with_request_or_answer(
    ex: Example, pool_ex: Example
) -> None:
    out = make_refusal(ex, DistractorPool([pool_ex]), CFG, seed=5)
    if out is None:
        return
    assert out.target_calls == []
    words = request_words(ex) | forms(w for t in ex.tools for w in content_words(t.name))
    for t in out.tools:
        assert not forms(content_words(t.name)) & words

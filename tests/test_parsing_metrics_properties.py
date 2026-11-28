"""Property tests for the parser and the metrics (M3.8)."""

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from toolsense.metrics import BootstrapConfig, ExampleScore, aggregate, calls_match
from toolsense.parsing import parse_output
from toolsense.prompting import target_text
from toolsense.schema import Tool, ToolCall

json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(10**9), 10**9),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(max_size=20),
)
json_values = st.recursive(
    json_scalars,
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=3)
    ),
    max_leaves=8,
)
names = st.text(
    alphabet=st.characters(categories=("L", "N"), include_characters="_."), min_size=1, max_size=20
)
calls = st.lists(
    st.builds(
        ToolCall,
        name=names,
        arguments=st.dictionaries(st.text(max_size=8), json_values, max_size=4),
    ),
    max_size=3,
)
CFG = BootstrapConfig(resamples=100, confidence=0.95, seed=3)


def tools_for(cs: list[ToolCall]) -> list[Tool]:
    return [Tool(name=n) for n in sorted({c.name for c in cs})]


@settings(max_examples=300, deadline=None)
@given(text=st.text(max_size=200))
def test_parser_never_raises_on_arbitrary_text(text: str) -> None:
    result = parse_output(text, [Tool(name="f")])
    assert result.valid_json or result.error


@settings(max_examples=300, deadline=None)
@given(cs=calls)
def test_round_trip_any_answer(cs: list[ToolCall]) -> None:
    result = parse_output(target_text(cs), tools_for(cs))
    assert result.valid_json and calls_match(result.calls, cs)
    assert result.unknown_names == []


@settings(max_examples=200, deadline=None)
@given(cs=calls, pad=st.sampled_from(["", " ", "\n", "\t\n "]), fence=st.booleans())
def test_whitespace_and_one_fence_are_tolerated(cs: list[ToolCall], pad: str, fence: bool) -> None:
    body = target_text(cs)
    text = f"```json\n{body}\n```" if fence else body
    assert parse_output(pad + text + pad, tools_for(cs)).valid_json


@settings(max_examples=200, deadline=None)
@given(cs=calls, junk=st.text(alphabet="abcxyz!?.", min_size=1, max_size=10))
def test_trailing_chatter_is_invalid(cs: list[ToolCall], junk: str) -> None:
    assert not parse_output(target_text(cs) + " " + junk, tools_for(cs)).valid_json


@settings(max_examples=200, deadline=None)
@given(cs=calls, data=st.data())
def test_call_matching_ignores_order_and_number_form(cs: list[ToolCall], data: Any) -> None:
    shuffled = data.draw(st.permutations(cs))
    assert calls_match(cs, shuffled) and calls_match(shuffled, cs)
    as_floats = [
        ToolCall(
            name=c.name,
            arguments={k: float(v) if type(v) is int else v for k, v in c.arguments.items()},
        )
        for c in cs
    ]
    assert calls_match(cs, as_floats)
    if cs:
        assert not calls_match(cs, cs[1:])


score_lists = st.lists(
    st.builds(
        lambda i, refusal, valid, em, calls_made, unknown: ExampleScore(
            id=str(i),
            gold_is_refusal=refusal,
            valid_json=valid,
            exact_match=valid and em,
            predicted_refusal=valid and calls_made == 0,
            predicted_calls=calls_made if valid else 0,
            unknown_calls=min(unknown, calls_made) if valid else 0,
        ),
        st.integers(),
        st.booleans(),
        st.booleans(),
        st.booleans(),
        st.integers(0, 3),
        st.integers(0, 3),
    ),
    min_size=1,
    max_size=60,
)


@settings(max_examples=150, deadline=None)
@given(scores=score_lists, data=st.data())
def test_metrics_are_bounded_and_order_free(scores: list[ExampleScore], data: Any) -> None:
    metrics = aggregate(scores, CFG)
    for name, m in metrics.items():
        # A percentile interval need not contain a ratio's point estimate; check bounds only.
        assert 0.0 <= m.low <= m.high <= 1.0 and 0.0 <= m.value <= 1.0
        limit = (
            sum(s.predicted_calls for s in scores)
            if name == "hallucinated_name_rate"
            else len(scores)
        )
        assert 0 < m.n <= limit
    shuffled = data.draw(st.permutations(scores))
    again = aggregate(shuffled, CFG)
    assert {k: v.value for k, v in metrics.items()} == {k: v.value for k, v in again.items()}
    assert metrics["exact_match"].n == len(scores)


@settings(max_examples=100, deadline=None)
@given(scores=score_lists)
def test_adding_a_correct_example_never_lowers_exact_match(scores: list[ExampleScore]) -> None:
    correct = ExampleScore(
        id="extra",
        gold_is_refusal=False,
        valid_json=True,
        exact_match=True,
        predicted_refusal=False,
        predicted_calls=1,
        unknown_calls=0,
    )
    before = aggregate(scores, CFG)["exact_match"].value
    assert aggregate([*scores, correct], CFG)["exact_match"].value >= before

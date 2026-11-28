from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from toolsense.augment.config import ValueSwapConfig
from toolsense.augment.values import CITIES, swap_values
from toolsense.schema import Example, Message, Tool, ToolCall

CFG = ValueSwapConfig(number_min_scale=0.5, number_max_scale=2.0, max_date_shift_days=400)


def make(message: str, args: dict[str, Any], props: dict[str, Any] | None = None) -> Example:
    props = props or {k: {"type": "string"} for k in args}
    tool = Tool(name="f", parameters={"type": "object", "properties": props})
    return Example(
        id="v1",
        tools=[tool],
        messages=[Message(role="user", content=message)],
        target_calls=[ToolCall(name="f", arguments=args)],
    )


def test_city_is_swapped_in_message_and_call() -> None:
    out = swap_values(make("Weather in Paris tomorrow?", {"city": "Paris"}), CFG, seed=1)
    assert out is not None
    new_city = out.target_calls[0].arguments["city"]
    assert new_city != "Paris" and new_city in CITIES
    assert out.messages[0].content == f"Weather in {new_city} tomorrow?"
    assert out.id == "v1-values"


def test_formatted_number_keeps_its_format() -> None:
    ex = make("My income is $75,000 a year.", {"income": 75000}, {"income": {"type": "number"}})
    out = swap_values(ex, CFG, seed=2)
    assert out is not None
    new = out.target_calls[0].arguments["income"]
    assert new != 75000 and 37500 <= new <= 150000
    assert f"${new:,} a year" in out.messages[0].content


def test_float_and_bounds_are_respected() -> None:
    props = {"rating": {"type": "number", "minimum": 0, "maximum": 5}}
    for seed in range(20):
        out = swap_values(make("Rate it 4.5 stars", {"rating": 4.5}, props), CFG, seed)
        if out is not None:
            rating = out.target_calls[0].arguments["rating"]
            assert 0 <= rating <= 5
            assert f"Rate it {rating} stars" == out.messages[0].content


def test_date_is_shifted() -> None:
    out = swap_values(make("Book it for 2024-03-15 please", {"date": "2024-03-15"}), CFG, seed=3)
    assert out is not None
    new = out.target_calls[0].arguments["date"]
    assert new != "2024-03-15"
    assert new in out.messages[0].content


def test_number_inside_another_number_is_not_touched() -> None:
    assert (
        swap_values(make("I need 15 items", {"n": 5}, {"n": {"type": "integer"}}), CFG, 1) is None
    )


def test_enum_bool_and_unknown_strings_are_left_alone() -> None:
    enum = {"unit": {"type": "string", "enum": ["Paris"]}}
    assert swap_values(make("Use Paris", {"unit": "Paris"}, enum), CFG, 1) is None
    flag = {"on": {"type": "boolean"}}
    assert swap_values(make("Turn on True", {"on": True}, flag), CFG, 1) is None
    assert swap_values(make("Translate hello", {"text": "hello"}), CFG, 1) is None


def test_same_value_in_two_arguments_is_swapped_identically() -> None:
    out = swap_values(
        make("Fly from London, return to London", {"a": "London", "b": "London"}), CFG, 4
    )
    assert out is not None
    a, b = out.target_calls[0].arguments["a"], out.target_calls[0].arguments["b"]
    assert a == b != "London"
    assert out.messages[0].content == f"Fly from {a}, return to {a}"


def test_untouched_argument_containing_swapped_text_skips_example() -> None:
    ex = make("Tours in New York City from New York", {"a": "New York City", "b": "New York"})
    assert swap_values(ex, CFG, seed=5) is None


def test_refusals_are_left_alone() -> None:
    ex = make("Hi", {}).model_copy(update={"target_calls": []})
    assert swap_values(ex, CFG, 1) is None


@settings(max_examples=150, deadline=None)
@given(
    city=st.sampled_from(CITIES),
    number=st.integers(2, 10**6),
    seed=st.integers(0, 1000),
)
def test_swapped_values_appear_in_message_and_call(city: str, number: int, seed: int) -> None:
    props = {"city": {"type": "string"}, "count": {"type": "integer"}}
    ex = make(f"Find {number:,} hotels in {city} now", {"city": city, "count": number}, props)
    out = swap_values(ex, CFG, seed)
    assert out is not None
    args, msg = out.target_calls[0].arguments, out.messages[0].content
    assert args["city"] != city and args["city"] in msg and city not in msg
    written = f"{args['count']:,}" if number >= 1000 else str(args["count"])
    assert args["count"] != number and written in msg


def test_number_order_is_preserved() -> None:
    props = {"min": {"type": "integer"}, "max": {"type": "integer"}}
    for seed in range(40):
        out = swap_values(
            make("A number between 10 and 12", {"min": 10, "max": 12}, props), CFG, seed
        )
        if out is not None:
            assert out.target_calls[0].arguments["min"] < out.target_calls[0].arguments["max"]


def test_swapped_number_inside_a_nested_argument_skips_example() -> None:
    props = {"tax_rate": {"type": "integer"}, "items": {"type": "array"}}
    args = {"tax_rate": 5, "items": [{"name": "notebook", "quantity": 5}]}
    ex = make("I bought 5 notebooks, tax rate is 5%", args, props)
    assert all(swap_values(ex, CFG, seed) is None for seed in range(10))


def test_dates_in_one_example_keep_their_order() -> None:
    props = {"start": {"type": "string"}, "end": {"type": "string"}}
    ex = make("From 2022-05-01 to 2022-11-13", {"start": "2022-05-01", "end": "2022-11-13"}, props)
    for seed in range(20):
        out = swap_values(ex, CFG, seed)
        assert out is not None
        a = out.target_calls[0].arguments
        assert a["start"] < a["end"]
        assert out.messages[0].content == f"From {a['start']} to {a['end']}"


def test_years_and_identifiers_are_never_swapped() -> None:
    for key in ("year", "birth_year", "order_id", "zipCode", "phone_number", "isbn"):
        ex = make("Value 1990 please", {key: 1990}, {key: {"type": "integer"}})
        assert swap_values(ex, CFG, 1) is None, key


def test_percentages_stay_within_100() -> None:
    props = {"tip_percentage": {"type": "number"}}
    for seed in range(30):
        out = swap_values(make("Tip 90 percent", {"tip_percentage": 90}, props), CFG, seed)
        if out is not None:
            assert 0 <= out.target_calls[0].arguments["tip_percentage"] <= 100


def test_two_cities_never_become_the_same_city() -> None:
    props = {"origin": {"type": "string"}, "destination": {"type": "string"}}
    ex = make("Fly from Paris to Rome", {"origin": "Paris", "destination": "Rome"}, props)
    for seed in range(50):
        out = swap_values(ex, CFG, seed)
        assert out is not None
        args = out.target_calls[0].arguments
        assert args["origin"] != args["destination"]

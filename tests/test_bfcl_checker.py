from typing import Any

import pytest

from toolsense.bfcl import BfclItem, to_json_schema
from toolsense.bfcl_checker import ast_check, check_bfcl, standardize_string
from toolsense.parsing import parse_output
from toolsense.schema import Example, Message, Tool

FUNC: dict[str, Any] = {
    "name": "calc.area",
    "description": "Area",
    "parameters": {
        "type": "dict",
        "properties": {
            "base": {"type": "integer"},
            "height": {"type": "float"},
            "unit": {"type": "string"},
            "dims": {"type": "array", "items": {"type": "integer"}},
            "flag": {"type": "boolean"},
        },
        "required": ["base", "height"],
    },
}
TRUTH = [
    {
        "calc.area": {
            "base": [10],
            "height": [5.0],
            "unit": ["meters", "m", ""],
            "dims": ["", [1, 2]],
            "flag": ["", False],
        }
    }
]


def check(args: dict[str, Any], name: str = "calc.area") -> tuple[bool, str | None]:
    return ast_check([FUNC], [{name: args}], TRUTH, "simple_python")


def test_gold_and_alternatives_pass() -> None:
    assert check({"base": 10, "height": 5.0})[0]
    assert check({"base": 10, "height": 5, "unit": "M"})[0]  # int for float, case-insensitive
    assert check({"base": 10, "height": 5.0, "unit": "Meters", "dims": [1, 2], "flag": False})[0]


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({"base": 10}, "simple_function_checker:missing_required"),
        ({"base": 10, "height": 5.0, "color": "red"}, "simple_function_checker:unexpected_param"),
        ({"base": 10.0, "height": 5.0}, "type_error:simple"),
        ({"base": True, "height": 5.0}, "type_error:simple"),
        ({"base": 11, "height": 5.0}, "value_error:others"),
        ({"base": 10, "height": 5.0, "unit": "feet"}, "value_error:string"),
        ({"base": 10, "height": 5.0, "dims": [2, 1]}, "value_error:list"),
    ],
)
def test_wrong_answers_fail_with_bfcl_error_types(args: dict[str, Any], error: str) -> None:
    assert check(args) == (False, error)


def test_wrong_name_and_count() -> None:
    assert check({"base": 10, "height": 5.0}, name="calc_area") == (
        False,
        "simple_function_checker:wrong_func_name",
    )
    assert ast_check([FUNC], [], TRUTH, "simple_python") == (False, "wrong_count")


def test_parallel_calls_match_in_any_order() -> None:
    truth = [
        {"calc.area": {"base": [1], "height": [1.0]}},
        {"calc.area": {"base": [2], "height": [2.0]}},
    ]
    a, b = {"calc.area": {"base": 1, "height": 1.0}}, {"calc.area": {"base": 2, "height": 2.0}}
    assert ast_check([FUNC], [b, a], truth, "parallel")[0]
    assert not ast_check([FUNC], [a, a], truth, "parallel")[0]


def test_standardize_string_like_bfcl() -> None:
    assert standardize_string("April 1, 2024") == standardize_string("april 1 2024")
    assert standardize_string("New_York") == "newyork"


def item(category: str, truth: list[Any]) -> BfclItem:
    tool = Tool(name=FUNC["name"], parameters=to_json_schema(FUNC["parameters"]))
    ex = Example(
        id="b1", tools=[tool], messages=[Message(role="user", content="q")], target_calls=[]
    )
    return BfclItem(category=category, example=ex, ground_truth=truth, functions=[FUNC])  # type: ignore[arg-type]


def test_check_bfcl_end_to_end() -> None:
    tools = item("simple_python", TRUTH).example.tools
    good = parse_output('[{"name": "calc.area", "arguments": {"base": 10, "height": 5}}]', tools)
    assert check_bfcl(item("simple_python", TRUTH), good).valid
    assert (
        check_bfcl(item("simple_python", TRUTH), parse_output("calc.area(10, 5)", tools)).error_type
        == "invalid_output"
    )


def test_irrelevance_needs_a_valid_empty_answer() -> None:
    tools = item("irrelevance", []).example.tools
    assert check_bfcl(item("irrelevance", []), parse_output("[]", tools)).valid
    called = parse_output('[{"name": "calc.area", "arguments": {}}]', tools)
    assert not check_bfcl(item("irrelevance", []), called).valid
    # Stricter than BFCL: text that is not valid output counts as wrong (D-029).
    assert not check_bfcl(item("irrelevance", []), parse_output("I can't help.", tools)).valid

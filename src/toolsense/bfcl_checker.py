"""BFCL's AST checker for the Python single-turn categories, ported (D-029).

Adapted from ``bfcl_eval/eval_checker/ast_eval/ast_checker.py`` in bfcl-eval 2026.3.23
(Gorilla project, UC Berkeley), licensed under the Apache License 2.0. BFCL's module
can't be imported without the leaderboard's full model registry and its heavy
dependencies, so the Python-language logic is reproduced here: the Java and JavaScript
branches and model-specific name conversion are left out, and results are simplified to
(valid, error type). ``scripts/validate_bfcl_checker.py`` checks that this port gives
the same verdict as BFCL's own code on every question and many perturbed answers.

Rules (as in BFCL): strings match case-insensitively, ignoring spaces and ``,./-_*^``;
an int is accepted for a float parameter; other types must match exactly; an optional
parameter may be left out only if ``""`` is among its acceptable values; parallel calls
match in any order. ToolSense's one difference: an irrelevance answer must be a valid
``[]``, because invalid output always counts as wrong.
"""

import re
from typing import Any

from pydantic import BaseModel, ConfigDict

from toolsense.bfcl import BfclItem
from toolsense.parsing import ParseResult

PYTHON_TYPE_MAPPING: dict[str, type] = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
NESTED_TYPES = ("array", "tuple")

Check = tuple[bool, str | None]  # (valid, error type)
OK: Check = (True, None)


class BfclResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    category: str
    valid: bool
    error_type: str | None = None


def standardize_string(text: str) -> str:
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", text).lower().replace("'", '"')


def _possible_answer_type(possible: list[Any]) -> type | None:
    for answer in possible:
        if answer != "":
            return type(answer)
    return None


def _type_check(
    value: Any, possible: list[Any], expected: type, nested: type | None
) -> tuple[bool, bool, str | None]:
    """Return (valid, is_variable, error type), following BFCL's type_checker."""
    answer_type = _possible_answer_type(possible)
    is_variable = answer_type is not None and answer_type != expected
    nested_failed = False
    if type(value) == expected:  # noqa: E721 (BFCL compares exact types)
        if nested is None:
            return True, is_variable, None
        elements: Any = value  # a list here; mypy narrows value too far after type()
        for item in possible:
            ok = True
            if type(item) == list:  # noqa: E721
                for element in elements:
                    if not _type_check(element, item, nested, None)[0]:
                        ok = False
                        break
            if ok:
                return True, is_variable, None
        nested_failed = True
    if answer_type is not None and type(value) == answer_type:  # noqa: E721
        # As in BFCL: a nested failure stays invalid even when the value looks like a variable.
        return not nested_failed, True, "type_error:nested" if nested_failed else None
    return False, False, "type_error:nested" if nested_failed else "type_error:simple"


def _standardize_list(values: list[Any]) -> list[Any]:
    return [standardize_string(v) if type(v) == str else v for v in values]  # noqa: E721


def _string_check(value: str, possible: list[Any]) -> Check:
    options = [standardize_string(p) for p in possible if type(p) == str]  # noqa: E721
    return OK if standardize_string(value) in options else (False, "value_error:string")


def _list_check(value: list[Any], possible: list[Any]) -> Check:
    options = [_standardize_list(p) for p in possible]
    return OK if _standardize_list(list(value)) in options else (False, "value_error:list")


def _dict_check(value: dict[str, Any], possible: list[Any]) -> Check:
    result: Check = (False, "dict_checker:unclear")
    for answer in possible:
        if answer == "":
            continue
        ok = True
        for key, item in value.items():
            if key not in answer:
                result, ok = (False, "value_error:dict_key"), False
                break
            item_std = standardize_string(item) if type(item) == str else item  # noqa: E721
            if item_std not in _standardize_list(answer[key]):
                result, ok = (False, "value_error:dict_value"), False
                break
        for key, options in answer.items():
            if key not in value and "" not in options:
                result, ok = (False, "value_error:dict_key"), False
                break
        if ok:
            return OK
    return result


def _list_dict_check(value: list[Any], possible: list[Any]) -> Check:
    result: Check = (False, "list_dict_checker:unclear")
    for answer in possible:
        if len(value) != len(answer):
            result = (False, "value_error:list_dict_count")
            continue
        ok = True
        for i, item in enumerate(value):
            result = _dict_check(item, [answer[i]])
            if not result[0]:
                ok = False
                break
        if ok:
            return OK
    return result


def simple_function_check(
    function: dict[str, Any], output: dict[str, dict[str, Any]], answer: dict[str, Any]
) -> Check:
    """Check one call (``{name: arguments}``) against one ground-truth call."""
    possible = next(iter(answer.values()))
    name = function["name"]
    details = function["parameters"]["properties"]
    required = function["parameters"]["required"]
    if name not in output:
        return False, "simple_function_checker:wrong_func_name"
    params = output[name]
    for param in required:
        if param not in params:
            return False, "simple_function_checker:missing_required"
    for param, value in params.items():
        if param not in details or param not in possible:
            return False, "simple_function_checker:unexpected_param"
        type_name = details[param]["type"]
        expected = PYTHON_TYPE_MAPPING[type_name]
        nested = None
        if type_name in NESTED_TYPES:
            nested = PYTHON_TYPE_MAPPING[details[param]["items"]["type"]]
        if type_name == "tuple" and type(value) == tuple:  # noqa: E721
            value = list(value)
        if type_name == "float" and type(value) == int:  # noqa: E721
            value = float(value)
        valid, is_variable, error = _type_check(value, possible[param], expected, nested)
        if not valid:
            return False, error
        if not is_variable:
            if expected is dict:
                check = _dict_check(value, possible[param])
            elif expected is list and nested is dict:
                check = _list_dict_check(value, possible[param])
            elif expected is str:
                check = _string_check(value, possible[param])
            elif expected is list:
                check = _list_check(value, possible[param])
            else:
                check = None
            if check is not None:
                if not check[0]:
                    return check
                continue
        if value not in possible[param]:
            return False, "value_error:others"
    for param in possible:
        if param not in params and "" not in possible[param]:
            return False, "simple_function_checker:missing_optional"
    return OK


def _find_function(functions: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(f for f in functions if f["name"] == name)


def ast_check(
    functions: list[dict[str, Any]],
    output: list[dict[str, dict[str, Any]]],
    answers: list[dict[str, Any]],
    category: str,
) -> Check:
    """BFCL's ast_checker for the Python simple, multiple and parallel categories."""
    if len(output) != len(answers):
        return False, "wrong_count"
    if "parallel" in category:
        matched: set[int] = set()
        for answer in answers:
            function = _find_function(functions, next(iter(answer)))
            for index, call in enumerate(output):
                if index not in matched and simple_function_check(function, call, answer)[0]:
                    matched.add(index)
                    break
            else:
                return False, "parallel:cannot_find_match"
        return OK
    function = _find_function(functions, next(iter(answers[0])))
    return simple_function_check(function, output[0], answers[0])


def check_bfcl(item: BfclItem, parsed: ParseResult) -> BfclResult:
    """Score one model output on one BFCL question."""
    base = {"id": item.example.id, "category": item.category}
    if not parsed.valid_json:
        return BfclResult(**base, valid=False, error_type="invalid_output")
    if item.category == "irrelevance":
        valid = not parsed.calls
        return BfclResult(**base, valid=valid, error_type=None if valid else "called_a_tool")
    output = [{c.name: c.arguments} for c in parsed.calls]
    valid, error = ast_check(item.functions, output, item.ground_truth, item.category)
    return BfclResult(**base, valid=valid, error_type=error)

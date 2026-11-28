"""Value swapping: change values consistently in the user message and the target call.

Why: the model should copy argument values from the request, not recall values that
were common in training ("New York", 75000). Only values that appear in the user
message are swapped, and every occurrence is replaced in both places:

- numbers (not booleans), keeping the message's formatting ("75,000", "4.5") and
  any ``minimum``/``maximum`` in the schema; parameters with an ``enum`` are left alone
- ISO dates (``2024-03-15``), shifted by a random number of days
- city, country and first-name values from small built-in lists (invented, generic data)

Swapped numbers in a call keep their order (``min < max`` stays true), all dates in an
example shift by the same number of days, years and identifiers (ids, zip codes, phone
numbers) are never swapped, and percentages stay within 0-100.
"""

import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from toolsense.augment.common import check_invariants, rng_for
from toolsense.augment.config import ValueSwapConfig
from toolsense.schema import Example, Message, Tool, ToolCall
from toolsense.text import split_words

NAME = "values"

CITIES = (
    "New York", "London", "Paris", "Tokyo", "Berlin", "Madrid", "Rome", "Sydney", "Toronto",
    "Chicago", "Boston", "Seattle", "Mumbai", "Delhi", "Singapore", "Dubai", "Lisbon",
    "Vienna", "Prague", "Oslo", "Dublin", "Cairo", "Nairobi", "Lima", "Bogota", "Austin",
    "Denver", "Miami", "Osaka", "Seoul", "Bangkok", "Istanbul", "Athens", "Warsaw", "Zurich",
)  # fmt: skip
COUNTRIES = (
    "Canada", "Mexico", "Brazil", "France", "Germany", "Spain", "Italy",
    "Japan", "China", "India", "Australia", "Kenya", "Egypt", "Norway", "Sweden", "Poland",
    "Portugal", "Ireland", "Chile", "Peru", "Thailand", "Vietnam", "Greece", "Turkey",
)  # fmt: skip
FIRST_NAMES = (
    "John", "Alice", "Bob", "Maria", "David", "Sarah", "James", "Emma", "Michael", "Olivia",
    "Daniel", "Sophia", "Liam", "Ava", "Noah", "Mia", "Lucas", "Zoe", "Omar", "Priya", "Chen",
    "Fatima", "Mateo", "Hana", "Ivan", "Amara", "Kenji", "Elena", "Tom", "Grace",
)  # fmt: skip
WORD_LISTS = (CITIES, COUNTRIES, FIRST_NAMES)
# Parameters whose numbers or strings are identifiers or calendar years, not quantities:
# scaling them by 0.5-2x would produce nonsense (year 3517, a different order id).
SKIP_PARAM_WORDS = frozenset(
    {"year", "id", "zip", "zipcode", "postal", "phone", "code", "pin", "isbn", "account", "ssn"}
)
PERCENT_WORDS = frozenset({"percent", "percentage"})
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _occurs(text: str, token: str) -> bool:
    return re.search(rf"(?<![\w.,]){re.escape(token)}(?![\w]|[.,]\d)", text) is not None


def _replace_all(text: str, replacements: dict[str, str]) -> str:
    """Replace every old text in one pass, so a new value is never replaced again."""
    olds = sorted(replacements, key=len, reverse=True)
    pattern = "|".join(re.escape(o) for o in olds)
    regex = re.compile(rf"(?<![\w.,])(?:{pattern})(?![\w]|[.,]\d)")
    return regex.sub(lambda m: replacements[m.group(0)], text)


def _number_forms(value: int | float) -> list[str]:
    """Ways a number may be written in the message, most specific first."""
    if isinstance(value, int):
        return [f"{value:,}", str(value)] if abs(value) >= 1000 else [str(value)]
    return [repr(value), f"{value:,}"] if abs(value) >= 1000 else [repr(value)]


def _new_number(
    value: int | float,
    spec: dict[str, Any],
    message: str,
    cfg: ValueSwapConfig,
    rng: random.Random,
) -> int | float | None:
    lo, hi = spec.get("minimum"), spec.get("maximum")
    for _ in range(10):
        scaled = value * rng.uniform(cfg.number_min_scale, cfg.number_max_scale)
        if isinstance(value, int):
            new: int | float = round(scaled)
        else:
            decimals = len(repr(value).split(".")[1]) if "." in repr(value) else 1
            new = round(scaled, decimals)
        if new == value or (lo is not None and new < lo) or (hi is not None and new > hi):
            continue
        if any(_occurs(message, form) for form in _number_forms(new)):
            continue  # the new number is already in the message, which would be ambiguous
        return new
    return None


def _format_like(old_form: str, old: int | float, new: int | float) -> str:
    if "," in old_form:
        return f"{new:,}"
    return repr(new) if isinstance(new, float) else str(new)


@dataclass
class _SwapState:
    """Choices shared by all values of one example."""

    date_shift: int  # one shift per example, so start and end dates keep their order
    chosen: set[str] = field(default_factory=set)  # new words already used


def _swap_value(
    key: str,
    value: Any,
    spec: dict[str, Any],
    message: str,
    cfg: ValueSwapConfig,
    rng: random.Random,
    state: _SwapState,
) -> tuple[Any, str, str] | None:
    """Return (new value, text to find, replacement text), or None if not swappable."""
    words = set(split_words(key))
    if "enum" in spec or isinstance(value, bool) or words & SKIP_PARAM_WORDS:
        return None
    if words & PERCENT_WORDS:
        spec = {**spec, "maximum": min(spec.get("maximum", 100), 100), "minimum": 0}
    if isinstance(value, int | float) and value != 0:
        for form in _number_forms(value):
            if _occurs(message, form):
                new = _new_number(value, spec, message, cfg, rng)
                if new is None:
                    return None
                return new, form, _format_like(form, value, new)
        return None
    if not isinstance(value, str) or not _occurs(message, value):
        return None
    if DATE_RE.match(value):
        try:
            d = date.fromisoformat(value)
        except ValueError:
            return None
        new_date = (d + timedelta(days=state.date_shift)).isoformat()
        return new_date, value, new_date
    for word_list in WORD_LISTS:
        if value in word_list:
            options = [
                w
                for w in word_list
                if w != value and w not in state.chosen and not _occurs(message, w)
            ]
            new_word = rng.choice(options)
            state.chosen.add(new_word)
            return new_word, value, new_word
    return None


def _properties(tool: Tool) -> dict[str, Any]:
    props = tool.parameters.get("properties")
    return props if isinstance(props, dict) else {}


def _leaves(value: Any) -> list[Any]:
    """All scalar values inside nested lists and objects."""
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in _leaves(v)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in _leaves(v)]
    return [value]


def _overlaps(untouched: list[Any], replacements: dict[str, str]) -> bool:
    """True if an argument we did not swap (at any depth) contains text we will replace."""
    leaves = [leaf for v in untouched for leaf in _leaves(v)]
    texts = [v for v in leaves if isinstance(v, str)]
    numbers = [v for v in leaves if isinstance(v, int | float) and not isinstance(v, bool)]
    texts += [f for v in numbers for f in _number_forms(v)]
    return any(_occurs(t, old) for t in texts for old in replacements)


def _order_preserved(old: list[ToolCall], new: list[ToolCall]) -> bool:
    """True if numeric arguments keep their relative order after swapping."""
    for a, b in zip(old, new, strict=True):
        keys = [k for k, v in a.arguments.items() if isinstance(v, int | float)]
        keys = [k for k in keys if not isinstance(a.arguments[k], bool)]
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1 :]:
                before = (a.arguments[k1] > a.arguments[k2]) - (a.arguments[k1] < a.arguments[k2])
                after = (b.arguments[k1] > b.arguments[k2]) - (b.arguments[k1] < b.arguments[k2])
                if before != after:
                    return False
    return True


def swap_values(ex: Example, cfg: ValueSwapConfig, seed: int) -> Example | None:
    """Return a copy with swapped values, or None if no value could be swapped."""
    if not ex.target_calls or len(ex.messages) != 1:
        return None
    rng = rng_for(seed, ex.id, NAME)
    state = _SwapState(date_shift=rng.randint(1, cfg.max_date_shift_days) * rng.choice((-1, 1)))
    message = ex.messages[0].content
    tools = {t.name: t for t in ex.tools}
    replacements: dict[str, str] = {}  # message text -> new text
    new_values: dict[str, Any] = {}  # repr of an old value -> its new value
    untouched: list[Any] = []
    new_calls = []
    for call in ex.target_calls:
        props = _properties(tools[call.name])
        args = dict(call.arguments)
        for key, value in call.arguments.items():
            if repr(value) in new_values:  # same value elsewhere: swap it the same way
                args[key] = new_values[repr(value)]
                continue
            spec = props.get(key, {})
            spec = spec if isinstance(spec, dict) else {}
            swapped = _swap_value(key, value, spec, message, cfg, rng, state)
            if swapped is None or swapped[1] in replacements:
                untouched.append(value)
                continue
            new_value, old_text, new_text = swapped
            replacements[old_text] = new_text
            new_values[repr(value)] = new_value
            args[key] = new_value
        new_calls.append(ToolCall(name=call.name, arguments=args))
    if not replacements or _overlaps(untouched, replacements):
        return None
    if not _order_preserved(ex.target_calls, new_calls):
        return None
    message = _replace_all(message, replacements)
    out = Example(
        id=f"{ex.id}-{NAME}",
        tools=ex.tools,
        messages=[Message(role="user", content=message)],
        target_calls=new_calls,
    )
    return check_invariants(out)

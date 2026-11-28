"""Metrics with 95% bootstrap confidence intervals (docs/eval-plan.md).

Per example:
- exact match: the output is valid and has the same calls as the gold answer (same
  names and arguments; call order ignored; 5 and 5.0 are equal)
- valid JSON: the output parses into the expected structure
- refusal: the output is a valid ``[]``

Aggregates: exact match overall, on call examples and on refusal examples (= refusal
accuracy); false-refusal rate (``[]`` when a tool fits); valid-JSON rate; and the
hallucinated-name rate (share of predicted calls naming a tool not in the list).
Invalid outputs count as wrong everywhere.
"""

import json
import random
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from toolsense.config import StrictModel
from toolsense.parsing import ParseResult
from toolsense.schema import Example, ToolCall


class BootstrapConfig(StrictModel):
    resamples: int = Field(ge=100)
    confidence: float = Field(gt=0.5, lt=1)
    seed: int


class ExampleScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    gold_is_refusal: bool
    valid_json: bool
    exact_match: bool
    predicted_refusal: bool
    predicted_calls: int
    unknown_calls: int


class MetricValue(BaseModel):
    value: float
    low: float
    high: float
    n: int


def _canonical(value: Any) -> Any:
    """Make equal JSON values compare equal: 5 == 5.0, dict key order ignored."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, list):
        return [_canonical(v) for v in value]
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in sorted(value.items())}
    return value


def _call_key(call: ToolCall) -> str:
    return json.dumps([call.name, _canonical(call.arguments)], sort_keys=True)


def calls_match(predicted: Sequence[ToolCall], gold: Sequence[ToolCall]) -> bool:
    """Same calls, ignoring order (a multiset comparison)."""
    return sorted(map(_call_key, predicted)) == sorted(map(_call_key, gold))


def score_example(gold: Example, parsed: ParseResult) -> ExampleScore:
    names = {t.name for t in gold.tools}
    valid = parsed.valid_json
    return ExampleScore(
        id=gold.id,
        gold_is_refusal=not gold.target_calls,
        valid_json=valid,
        exact_match=valid and calls_match(parsed.calls, gold.target_calls),
        predicted_refusal=valid and not parsed.calls,
        predicted_calls=len(parsed.calls),
        unknown_calls=sum(c.name not in names for c in parsed.calls),
    )


Statistic = Callable[[Sequence[ExampleScore]], float | None]


def _mean(pick: Callable[[ExampleScore], bool], keep: Callable[[ExampleScore], bool]) -> Statistic:
    def stat(scores: Sequence[ExampleScore]) -> float | None:
        values = [pick(s) for s in scores if keep(s)]
        return sum(values) / len(values) if values else None

    return stat


def _hallucination_rate(scores: Sequence[ExampleScore]) -> float | None:
    total = sum(s.predicted_calls for s in scores)
    return sum(s.unknown_calls for s in scores) / total if total else None


def _all(s: ExampleScore) -> bool:
    return True


def _count(keep: Callable[[ExampleScore], bool]) -> Callable[[Sequence[ExampleScore]], int]:
    return lambda scores: sum(1 for s in scores if keep(s))


def _predicted_calls(scores: Sequence[ExampleScore]) -> int:
    return sum(s.predicted_calls for s in scores)


Counter_ = Callable[[Sequence[ExampleScore]], int]
STATISTICS: dict[str, tuple[Statistic, Counter_]] = {
    # name: (statistic, what n counts)
    "exact_match": (_mean(lambda s: s.exact_match, _all), _count(_all)),
    "exact_match_calls": (
        _mean(lambda s: s.exact_match, lambda s: not s.gold_is_refusal),
        _count(lambda s: not s.gold_is_refusal),
    ),
    "refusal_accuracy": (
        _mean(lambda s: s.predicted_refusal, lambda s: s.gold_is_refusal),
        _count(lambda s: s.gold_is_refusal),
    ),
    "false_refusal_rate": (
        _mean(lambda s: s.predicted_refusal, lambda s: not s.gold_is_refusal),
        _count(lambda s: not s.gold_is_refusal),
    ),
    "valid_json": (_mean(lambda s: s.valid_json, _all), _count(_all)),
    # n is the number of predicted calls (the denominator); read it next to valid_json,
    # because invalid outputs make no calls and so drop out of this rate.
    "hallucinated_name_rate": (_hallucination_rate, _predicted_calls),
}


def percentile_interval(draws: Sequence[float], confidence: float) -> tuple[float, float]:
    """Percentile interval of bootstrap draws (shared by all bootstrap code)."""
    values = sorted(draws)
    alpha = (1 - confidence) / 2
    last = len(values) - 1
    return values[round(alpha * last)], values[round((1 - alpha) * last)]


def bootstrap_ci(
    scores: Sequence[ExampleScore], stat: Statistic, cfg: BootstrapConfig
) -> tuple[float, float] | None:
    """Percentile bootstrap interval, resampling examples with replacement."""
    rng = random.Random(cfg.seed)
    values = []
    for _ in range(cfg.resamples):
        v = stat(rng.choices(scores, k=len(scores)))
        if v is not None:
            values.append(v)
    return percentile_interval(values, cfg.confidence) if values else None


def aggregate(scores: Sequence[ExampleScore], cfg: BootstrapConfig) -> dict[str, MetricValue]:
    """Every metric with its bootstrap interval and the count it is computed over."""
    out: dict[str, MetricValue] = {}
    for name, (stat, counts) in STATISTICS.items():
        value = stat(scores)
        if value is None:
            continue
        ci = bootstrap_ci(scores, stat, cfg) or (value, value)
        out[name] = MetricValue(value=value, low=ci[0], high=ci[1], n=counts(scores))
    return out

"""Invariants every augmented example must satisfy (docs/data.md, "Augmentation")."""

import re
from pathlib import Path
from typing import Any

import pytest
from augment_strategies import call_with_values_in_message, tools_and_call
from hypothesis import given, settings
from hypothesis import strategies as st

from toolsense.augment.config import AugmentConfig
from toolsense.augment.distractors import DistractorPool, add_distractors, content_words
from toolsense.augment.refusals import forms, make_refusal, request_words
from toolsense.augment.schema import perturb_schema
from toolsense.augment.values import swap_values
from toolsense.config import load_config
from toolsense.data.filter import content_problem
from toolsense.data.split import tool_key
from toolsense.schema import Example

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "augment.yaml", AugmentConfig)
TRAIN = ROOT / "data" / "processed" / "train.jsonl"


def augment_all(ex: Example, pool: DistractorPool, seed: int) -> dict[str, Example | None]:
    return {
        "schema": perturb_schema(ex, CFG.schema_perturbation, seed),
        "distractor": add_distractors(ex, pool, CFG.distractors, seed),
        "values": swap_values(ex, CFG.value_swap, seed),
        "refusal": make_refusal(ex, pool, CFG.refusals, seed),
    }


def leaves(value: Any, path: str = "") -> dict[str, Any]:
    """Scalar values inside nested arguments, keyed by their path."""
    if isinstance(value, dict):
        return {p: v for k, x in value.items() for p, v in leaves(x, f"{path}.{k}").items()}
    if isinstance(value, list):
        return {p: v for i, x in enumerate(value) for p, v in leaves(x, f"{path}[{i}]").items()}
    return {path: value}


def mentioned(text: str, value: Any) -> bool:
    if isinstance(value, bool) or value is None or value == "":
        return False
    forms = {str(value)}
    if isinstance(value, int | float):
        forms.add(f"{value:,}")
    return any(re.search(rf"(?<![\w.,]){re.escape(f)}(?![\w]|[.,]\d)", text) for f in forms)


def assert_invariants(kind: str, ex: Example, out: Example) -> None:
    # Shared: valid tools, every call names a listed tool, arguments satisfy its schema.
    assert content_problem(out) is None, (kind, out.id)
    assert out.id == f"{ex.id}-{kind}"
    if kind == "schema":
        assert len(out.target_calls) == len(ex.target_calls)
        assert out.messages == ex.messages
    elif kind == "distractor":
        assert out.target_calls == ex.target_calls
        original = {tool_key(t.name) for t in ex.tools}
        assert original <= {tool_key(t.name) for t in out.tools}
    elif kind == "values":
        before, after = ex.messages[0].content, out.messages[0].content
        for old, new in zip(ex.target_calls, out.target_calls, strict=True):
            old_leaves, new_leaves = leaves(old.arguments), leaves(new.arguments)
            assert old_leaves.keys() == new_leaves.keys()
            for path, old_value in old_leaves.items():
                # Anything the request mentioned, at any depth, is still mentioned.
                if mentioned(before, old_value):
                    assert mentioned(after, new_leaves[path]), (path, new_leaves[path], after)
    elif kind == "refusal":
        assert out.target_calls == []
        blocked = request_words(ex) | forms(w for t in ex.tools for w in content_words(t.name))
        assert all(not forms(content_words(t.name)) & blocked for t in out.tools)


@settings(max_examples=150, deadline=None)
@given(ex=tools_and_call(), pool_ex=tools_and_call(), seed=st.integers(0, 10_000))
def test_every_augmentation_keeps_invariants(ex: Example, pool_ex: Example, seed: int) -> None:
    for kind, out in augment_all(ex, DistractorPool([pool_ex]), seed).items():
        if out is not None:
            assert_invariants(kind, ex, out)


@settings(max_examples=150, deadline=None)
@given(ex=call_with_values_in_message(), seed=st.integers(0, 10_000))
def test_value_swap_changes_mentioned_values_consistently(ex: Example, seed: int) -> None:
    out = swap_values(ex, CFG.value_swap, seed)
    if out is None:  # skipping is allowed (e.g. no safe new number); a wrong swap is not
        return
    assert_invariants("values", ex, out)
    msg = out.messages[0].content
    for key, old_value in ex.target_calls[0].arguments.items():
        new_value = out.target_calls[0].arguments[key]
        commas = isinstance(old_value, int) and old_value >= 1000  # message wrote "75,000"
        old_text = f"{old_value:,}" if isinstance(old_value, int) else old_value
        new_text = f"{new_value:,}" if commas else str(new_value)
        assert f" {new_text}" in msg
        if new_value != old_value:
            boundary = rf"(?<![\w.,]){re.escape(str(old_text))}(?![\w]|[.,]\d)"
            assert re.search(boundary, msg) is None, (old_text, msg)


@pytest.mark.skipif(not TRAIN.is_file(), reason="processed data not built on this machine")
def test_augmentations_hold_on_a_real_train_sample() -> None:
    from toolsense.data.build import read_jsonl

    train = read_jsonl(TRAIN)
    pool = DistractorPool(train)
    for ex in train[::40]:  # about 420 examples, a few seconds
        for kind, out in augment_all(ex, pool, CFG.seed).items():
            if out is not None:
                assert_invariants(kind, ex, out)

"""Helpers shared by all augmentations: seeded randomness and the invariant check."""

import random

from toolsense.data.filter import content_problem
from toolsense.schema import Example
from toolsense.text import split_words

__all__ = ["InvariantError", "check_invariants", "join_words", "rng_for", "split_words"]


class InvariantError(ValueError):
    """An augmented example broke an invariant (docs/data.md, "Augmentation")."""


def rng_for(seed: int, example_id: str, augmentation: str) -> random.Random:
    """A random generator that depends only on the seed, the example and the augmentation."""
    return random.Random(f"{seed}:{augmentation}:{example_id}")


def check_invariants(ex: Example) -> Example:
    """Raise if any target call names a missing tool or breaks its tool's schema."""
    problem = content_problem(ex)
    if problem is not None:
        raise InvariantError(f"{ex.id}: {problem}")
    return ex


def join_words(words: list[str], style: str) -> str:
    if style == "camel":
        return words[0] + "".join(w.capitalize() for w in words[1:])
    if style == "pascal":
        return "".join(w.capitalize() for w in words)
    return "_".join(words)

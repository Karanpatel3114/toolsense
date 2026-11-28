"""Small text helpers shared by the data and augmentation code."""

import re


def split_words(name: str) -> list[str]:
    """Split snake_case, camelCase, kebab-case, dotted or spaced names into lowercase words."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [w.lower() for w in re.split(r"[\s_\-.]+", spaced) if w]


def singular(word: str) -> str:
    """Fold a simple plural ("movies" -> "movie", "taxes" -> "taxe", "class" stays)."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def name_key(name: str) -> str:
    """Normalize a function name so style variants of the same tool compare equal.

    ``calculate_tip``, ``calculateTip``, ``calculate tip`` and ``calculatetip`` all map
    to ``calculatetip``; ``get_movies`` and ``get_movie`` both map to ``getmovie``.
    """
    words = split_words(name) or [name.strip().lower()]
    return "".join(singular(w) for w in words)

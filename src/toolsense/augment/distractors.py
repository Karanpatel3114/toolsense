"""Distractor tools: add look-alike tools that are not the answer.

Why: with only one or two tools in the list, picking the right one is easy. Real
agents see many similar tools (``get_stock_price`` next to ``get_stock_news``), so the
model must read names and descriptions carefully.

Distractors are real tools from the **train split only** (so dev and test tools never
leak in). A candidate is a look-alike if it shares a content word with a tool in the
example. Near-duplicates are excluded, so the gold answer stays unambiguous:
candidates whose name's content words are a subset or superset of an existing
tool's (``save_contact`` next to ``create_contact``), or whose description overlaps
too much with an existing tool's description. Distractors are only added to
examples that make a call; adding a tool to a refusal could make it answerable.
"""

import random
from collections import defaultdict
from collections.abc import Iterable

from toolsense.augment.common import check_invariants, rng_for, split_words
from toolsense.augment.config import DistractorConfig
from toolsense.data.split import tool_key
from toolsense.schema import Example, Tool

NAME = "distractor"
GENERIC_WORDS = frozenset(
    "get fetch retrieve calculate compute search find create generate check send book add "  # noqa: SIM905
    "update delete convert play track list set make the a an of for to by and or in on with "
    "info information details data random new current save".split()
)


def content_words(name: str) -> frozenset[str]:
    """Words of a function name that say *what* it works on, not the verb."""
    return frozenset(w for w in split_words(name) if w not in GENERIC_WORDS)


def description_overlap(a: str, b: str) -> float:
    """Jaccard overlap of the lowercase word sets of two descriptions."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


class DistractorPool:
    """Unique tools from the train split, indexed by content word."""

    def __init__(self, train: Iterable[Example]) -> None:
        tools: dict[str, Tool] = {}
        for ex in train:
            for t in ex.tools:
                tools.setdefault(tool_key(t.name), t)
        self.tools: list[Tool] = [tools[k] for k in sorted(tools)]
        self.by_word: dict[str, list[Tool]] = defaultdict(list)
        for t in self.tools:
            for w in content_words(t.name):
                self.by_word[w].append(t)

    def candidates(self, ex: Example, max_overlap: float) -> tuple[list[Tool], list[Tool]]:
        """Return (look-alikes, other usable tools) for ``ex``, excluding near-duplicates."""
        present = {tool_key(t.name) for t in ex.tools}
        present_words = [content_words(t.name) for t in ex.tools]

        def usable(t: Tool) -> bool:
            if tool_key(t.name) in present:
                return False
            words = content_words(t.name)
            if any(words <= p or p <= words for p in present_words):
                return False  # same subject, e.g. save_contact next to create_contact
            return all(
                description_overlap(t.description, e.description) < max_overlap for e in ex.tools
            )

        lookalike_keys: dict[str, Tool] = {}
        for words in present_words:
            for w in sorted(words):
                for t in self.by_word.get(w, []):
                    lookalike_keys.setdefault(tool_key(t.name), t)
        lookalikes = [t for t in lookalike_keys.values() if usable(t)]
        return lookalikes, [t for t in self.tools if usable(t)]


def add_distractors(
    ex: Example, pool: DistractorPool, cfg: DistractorConfig, seed: int
) -> Example | None:
    """Return a copy of ``ex`` with look-alike tools inserted, or None if not applicable."""
    if not ex.target_calls:
        return None
    rng = rng_for(seed, ex.id, NAME)
    n = rng.randint(cfg.min_added, cfg.max_added)
    lookalikes, others = pool.candidates(ex, cfg.max_description_overlap)
    chosen = rng.sample(lookalikes, min(n, len(lookalikes)))
    if len(chosen) < n:
        rest = [t for t in others if t not in chosen]
        chosen += _sample(rest, n - len(chosen), rng)
    if not chosen:
        return None
    tools = list(ex.tools)
    for t in chosen:
        tools.insert(rng.randint(0, len(tools)), t)
    out = Example(
        id=f"{ex.id}-{NAME}", tools=tools, messages=ex.messages, target_calls=ex.target_calls
    )
    return check_invariants(out)


def _sample(tools: list[Tool], k: int, rng: random.Random) -> list[Tool]:
    return rng.sample(tools, min(k, len(tools)))

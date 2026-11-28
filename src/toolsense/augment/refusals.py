"""Refusal examples: pair a request with tools that can't satisfy it, target ``[]``.

Why: Glaive's own refusals repeat a few generic requests ("order a pizza"). Making
new refusals from real call requests teaches the model to check whether any listed
tool fits, instead of guessing that an unfamiliar tool might.

A request that originally called tool T gets 1 to N train tools that are unrelated:
none of a candidate's name words (verbs ignored, plurals folded) appears in the
request or in T's name, and its description shares little with T's. The original
tools are removed, so the correct answer is ``[]``.
"""

import re
from collections.abc import Iterable

from toolsense.augment.common import check_invariants, rng_for
from toolsense.augment.config import RefusalConfig
from toolsense.augment.distractors import DistractorPool, content_words, description_overlap
from toolsense.schema import Example, Tool

NAME = "refusal"


def forms(words: Iterable[str]) -> set[str]:
    """Each word plus its plausible singulars, so "movies" matches "movie", "cities" "city"."""
    out: set[str] = set()
    for w in words:
        out.add(w)
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            out.add(w[:-1])
            if w.endswith("ies"):
                out.add(w[:-3] + "y")
            if w.endswith("es"):
                out.add(w[:-2])
    return out


def request_words(ex: Example) -> set[str]:
    text = " ".join(m.content for m in ex.messages).lower()
    return forms(re.findall(r"[a-z]+", text))


def unrelated(tool: Tool, request: set[str], answer_tools: list[Tool], max_overlap: float) -> bool:
    """True if ``tool`` shares no subject words with the request or the original answer."""
    words = forms(content_words(tool.name))
    if not words or words & request:
        return False
    for t in answer_tools:
        if words & forms(content_words(t.name)):
            return False
        if description_overlap(tool.description, t.description) >= max_overlap:
            return False
    return True


def make_refusal(
    ex: Example, pool: DistractorPool, cfg: RefusalConfig, seed: int
) -> Example | None:
    """Return a refusal built from a call example, or None if not applicable."""
    if not ex.target_calls:
        return None
    rng = rng_for(seed, ex.id, NAME)
    request = request_words(ex)
    candidates = [
        t for t in pool.tools if unrelated(t, request, ex.tools, cfg.max_description_overlap)
    ]
    n = rng.randint(cfg.min_tools, cfg.max_tools)
    if len(candidates) < n:
        return None
    out = Example(
        id=f"{ex.id}-{NAME}", tools=rng.sample(candidates, n), messages=ex.messages, target_calls=[]
    )
    return check_invariants(out)

"""Split examples into train, dev and test so that no tool appears in two splits.

Grouping by whole tool sets is not enough: an example with tools {A} and another
with {A, B} have different sets but share tool A. Linking examples that share a
tool collapses 94% of the data into one group (D-020), so instead each normalized
tool *name* is assigned to exactly one split:

1. Count how many examples use each tool name.
2. Shuffle the names with a fixed seed, then fill dev and test up to their target
   example counts without overshooting; every other name goes to train. Very
   common tools (used by more than ``max_heldout_usage`` examples) always go to
   train, so a few popular tools can't fill dev or test on their own.
3. An example goes to the split that owns all of its tools. Examples whose tools
   belong to different splits are dropped and counted as ``cross_split``.
4. Repeated prompts are limited (D-021, :func:`deduplicate_prompts`).
"""

import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from toolsense.schema import Example
from toolsense.text import name_key

Split = Literal["train", "dev", "test"]
SPLITS: tuple[Split, ...] = ("train", "dev", "test")


def tool_key(name: str) -> str:
    """Normalize a function name so style variants count as the same tool.

    ``calculate_tip``, ``calculateTip`` and ``calculatetip`` are one tool (see
    :func:`toolsense.text.name_key`), so they can never land in different splits.
    """
    return name_key(name)


def example_tool_keys(ex: Example) -> set[str]:
    return {tool_key(t.name) for t in ex.tools}


def assign_tools(
    examples: Sequence[Example],
    dev_fraction: float,
    test_fraction: float,
    seed: int,
    max_heldout_usage: int,
) -> dict[str, Split]:
    """Assign every tool name to one split, filling dev and test to their targets."""
    usage: Counter[str] = Counter(k for ex in examples for k in example_tool_keys(ex))
    names = sorted(usage)
    random.Random(seed).shuffle(names)
    budget: dict[Split, float] = {
        "dev": dev_fraction * len(examples),
        "test": test_fraction * len(examples),
    }
    filled: Counter[str] = Counter()
    assignment: dict[str, Split] = {}
    for name in names:
        target: Split = "train"
        if usage[name] <= max_heldout_usage:
            for split in ("dev", "test"):
                if filled[split] + usage[name] <= budget[split]:
                    target = split
                    break
        filled[target] += usage[name]
        assignment[name] = target
    return assignment


@dataclass
class SplitReport:
    seed: int
    examples: Counter[str] = field(default_factory=Counter)
    with_calls: Counter[str] = field(default_factory=Counter)
    tools: Counter[str] = field(default_factory=Counter)
    cross_split: int = 0
    prompt_repeats_dropped: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "examples": {s: self.examples[s] for s in SPLITS},
            "with_calls": {s: self.with_calls[s] for s in SPLITS},
            "tools": {s: self.tools[s] for s in SPLITS},
            "dropped_cross_split": self.cross_split,
            "dropped_prompt_repeats": {s: self.prompt_repeats_dropped[s] for s in SPLITS},
        }

    def to_markdown(self) -> str:
        lines = [
            "# Split report",
            "",
            f"Seed: {self.seed}. Each tool name belongs to exactly one split (D-020).",
            "",
            "| Split | Examples | With a call | With `[]` | Tool names |",
            "|---|---|---|---|---|",
        ]
        for s in SPLITS:
            n, c = self.examples[s], self.with_calls[s]
            lines.append(f"| {s} | {n} | {c} | {n - c} | {self.tools[s]} |")
        lines += ["", f"Dropped because their tools span two splits: {self.cross_split}"]
        repeats = ", ".join(f"{s} {self.prompt_repeats_dropped[s]}" for s in SPLITS)
        lines += [f"Dropped as repeated prompts (D-021): {repeats}"]
        return "\n".join(lines) + "\n"


def split_examples(
    examples: Iterable[Example], assignment: dict[str, Split], seed: int
) -> tuple[dict[Split, list[Example]], SplitReport]:
    """Place each example in the split that owns all of its tools."""
    out: dict[Split, list[Example]] = {s: [] for s in SPLITS}
    report = SplitReport(seed=seed)
    for ex in examples:
        owners = {assignment[k] for k in example_tool_keys(ex)}
        if len(owners) != 1:
            report.cross_split += 1
            continue
        split = owners.pop()
        out[split].append(ex)
        report.examples[split] += 1
        report.with_calls[split] += bool(ex.target_calls)
    report.tools.update(assignment.values())
    return out, report


def prompt_key(ex: Example) -> str:
    """Normalize the user request so case and spacing differences count as the same prompt."""
    return " ".join(" ".join(m.content for m in ex.messages).lower().split())


def limit_prompt_repeats(examples: Iterable[Example], max_per_prompt: int) -> list[Example]:
    """Keep at most ``max_per_prompt`` examples per normalized prompt, in input order."""
    seen: Counter[str] = Counter()
    kept = []
    for ex in examples:
        key = prompt_key(ex)
        if seen[key] < max_per_prompt:
            seen[key] += 1
            kept.append(ex)
    return kept


def deduplicate_prompts(
    splits: dict[Split, list[Example]], train_max_per_prompt: int, report: SplitReport
) -> dict[Split, list[Example]]:
    """Limit prompt repeats (D-021).

    Train keeps up to ``train_max_per_prompt`` copies of a prompt (each with different
    tools). Test keeps one example per prompt and drops prompts seen in train; dev does
    the same and also drops prompts that are in test, so tuning on dev never sees a
    test request. Held-out scores measure unseen requests as well as unseen tools.
    """
    train_prompts = {prompt_key(ex) for ex in splits["train"]}
    out: dict[Split, list[Example]] = {
        "train": limit_prompt_repeats(splits["train"], train_max_per_prompt)
    }
    test = [ex for ex in splits["test"] if prompt_key(ex) not in train_prompts]
    out["test"] = limit_prompt_repeats(test, 1)
    blocked = train_prompts | {prompt_key(ex) for ex in out["test"]}
    out["dev"] = limit_prompt_repeats(
        [ex for ex in splits["dev"] if prompt_key(ex) not in blocked], 1
    )
    for split in SPLITS:
        report.prompt_repeats_dropped[split] = len(splits[split]) - len(out[split])
        report.examples[split] = len(out[split])
        report.with_calls[split] = sum(bool(ex.target_calls) for ex in out[split])
    return out

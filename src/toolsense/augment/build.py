"""Build the plain and augmented training sets for the augmentation ablation.

Usage: ``uv run python -m toolsense.augment --config configs/augment.yaml``

Both sets have exactly as many examples as the train split, so the SFT comparison
changes one thing only: what the examples contain. Only the train split is read;
dev and test are never augmented.
"""

import argparse
import json
import logging
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsense.augment.config import AugmentationName, AugmentConfig
from toolsense.augment.distractors import DistractorPool, add_distractors
from toolsense.augment.refusals import make_refusal
from toolsense.augment.schema import perturb_schema
from toolsense.augment.values import swap_values
from toolsense.config import load_config
from toolsense.data.build import load_token_counter, read_jsonl, write_jsonl
from toolsense.data.config import DataConfig
from toolsense.data.filter import TokenCounter, example_text
from toolsense.data.split import tool_key
from toolsense.schema import Example

logger = logging.getLogger(__name__)

AUGMENTATIONS: tuple[AugmentationName, ...] = ("schema", "distractor", "values", "refusal")


@dataclass
class AugmentReport:
    seed: int
    train_size: int = 0
    available: Counter[str] = field(default_factory=Counter)
    too_long: Counter[str] = field(default_factory=Counter)
    used: Counter[str] = field(default_factory=Counter)
    with_calls: dict[str, int] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "train_size": self.train_size,
            "available": dict(self.available),
            "dropped_too_long": dict(self.too_long),
            "used_in_augmented_set": dict(self.used),
            "with_calls": self.with_calls,
            "config": self.config,
        }

    def to_markdown(self) -> str:
        n = self.train_size
        lines = [
            "# Augmentation report",
            "",
            f"Seed: {self.seed}. Both training sets have {n} examples (the train split's size).",
            "",
            "| Augmentation | Generated | Dropped (too long) | Used in the augmented set |",
            "|---|---|---|---|",
        ]
        for a in AUGMENTATIONS:
            lines.append(f"| {a} | {self.available[a]} | {self.too_long[a]} | {self.used[a]} |")
        lines.append(f"| original | {n} | 0 | {self.used['original']} |")
        lines += ["", "| Set | Examples | With a call | With `[]` |", "|---|---|---|---|"]
        for name, calls in self.with_calls.items():
            lines.append(f"| {name} | {n} | {calls} | {n - calls} |")
        return "\n".join(lines) + "\n"


def heldout_tool_keys(assignment_path: Path) -> frozenset[str]:
    """Normalized names of every dev and test tool, from the saved split assignment."""
    assignment: dict[str, str] = json.loads(assignment_path.read_text())
    return frozenset(name for name, split in assignment.items() if split != "train")


class HeldoutToolError(ValueError):
    """An augmented example contains a dev or test tool."""


def assert_no_heldout_tools(examples: Sequence[Example], heldout: frozenset[str]) -> None:
    for ex in examples:
        leaked = {t.name for t in ex.tools if tool_key(t.name) in heldout}
        if leaked:
            raise HeldoutToolError(f"{ex.id} uses held-out tools {sorted(leaked)}")


def generate(
    train: Sequence[Example],
    cfg: AugmentConfig,
    count_tokens: TokenCounter,
    max_tokens: int,
    report: AugmentReport,
    heldout: frozenset[str] = frozenset(),
) -> dict[AugmentationName, list[Example]]:
    """Run every augmentation over the train split and keep outputs within the token limit."""
    pool = DistractorPool(train)
    makers: dict[AugmentationName, Callable[[Example], Example | None]] = {
        "schema": lambda e: perturb_schema(e, cfg.schema_perturbation, cfg.seed, heldout),
        "distractor": lambda e: add_distractors(e, pool, cfg.distractors, cfg.seed),
        "values": lambda e: swap_values(e, cfg.value_swap, cfg.seed),
        "refusal": lambda e: make_refusal(e, pool, cfg.refusals, cfg.seed),
    }
    out: dict[AugmentationName, list[Example]] = {a: [] for a in AUGMENTATIONS}
    for name in AUGMENTATIONS:
        for ex in train:
            aug = makers[name](ex)
            if aug is None:
                continue
            if count_tokens(example_text(aug)) > max_tokens:
                report.too_long[name] += 1
                continue
            out[name].append(aug)
        report.available[name] = len(out[name])
        logger.info("%s: %d augmented examples", name, len(out[name]))
    return out


def mix(
    train: Sequence[Example],
    generated: dict[AugmentationName, list[Example]],
    cfg: AugmentConfig,
    report: AugmentReport,
) -> tuple[list[Example], list[Example]]:
    """Return (plain, augmented) sets, both exactly ``len(train)`` examples, shuffled."""
    rng = random.Random(cfg.seed)
    n = len(train)
    n_aug = round(n * cfg.mix.augmented_fraction)
    quotas = {a: round(n_aug * cfg.mix.weights.get(a, 0.0)) for a in AUGMENTATIONS}
    quotas["schema"] += n_aug - sum(quotas.values())  # rounding remainder
    augmented: list[Example] = []
    for a in AUGMENTATIONS:
        if quotas[a] > len(generated[a]):
            raise ValueError(f"{a}: need {quotas[a]} examples, only {len(generated[a])} generated")
        augmented += rng.sample(generated[a], quotas[a])
        report.used[a] = quotas[a]
    augmented += rng.sample(list(train), n - n_aug)
    report.used["original"] = n - n_aug
    plain = list(train)
    rng.shuffle(plain)
    rng.shuffle(augmented)
    assert len(plain) == len(augmented) == n
    report.with_calls = {
        "plain": sum(bool(e.target_calls) for e in plain),
        "augmented": sum(bool(e.target_calls) for e in augmented),
    }
    return plain, augmented


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/augment.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, AugmentConfig)
    if cfg.train_path.name != "train.jsonl":
        raise ValueError("augmentation reads the train split only")
    data_cfg = load_config(cfg.data_config, DataConfig)
    count_tokens = load_token_counter(data_cfg.tokenizer, data_cfg.raw_dir.parent / "tokenizer")
    train = read_jsonl(cfg.train_path)
    report = AugmentReport(seed=cfg.seed, train_size=len(train), config=cfg.model_dump(mode="json"))
    heldout = heldout_tool_keys(data_cfg.processed_dir / "split_assignment.json")
    generated = generate(train, cfg, count_tokens, data_cfg.filter.max_tokens, report, heldout)
    plain, augmented = mix(train, generated, cfg, report)
    assert_no_heldout_tools(augmented, heldout)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(cfg.out_dir / "train_plain.jsonl", plain)
    write_jsonl(cfg.out_dir / "train_augmented.jsonl", augmented)
    (cfg.out_dir / "augment_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    (cfg.out_dir / "augment_report.md").write_text(report.to_markdown())
    logger.info("wrote %d plain and %d augmented examples", len(plain), len(augmented))

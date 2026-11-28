"""Build the 50-example golden set for the CI evaluation gate (docs/data.md, M3.7).

Usage: ``uv run python -m toolsense.golden --config configs/eval.yaml``

Examples come from the **dev** split only (never test), chosen with a fixed seed so the
set never changes silently: single calls with one tool, calls whose tool list also holds
another tool (a natural distractor), and refusals. Glaive has no multi-call examples, so
the golden set has none either.
"""

import argparse
import logging
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import Field

from toolsense.config import StrictModel, read_yaml
from toolsense.data.build import read_jsonl, write_jsonl
from toolsense.schema import Example

logger = logging.getLogger(__name__)


class GoldenConfig(StrictModel):
    seed: int
    single_call: int = Field(ge=0)
    call_with_distractor: int = Field(ge=0)
    refusal: int = Field(ge=0)
    output: Path


KINDS: dict[str, Callable[[Example], bool]] = {
    "single_call": lambda e: len(e.target_calls) == 1 and len(e.tools) == 1,
    "call_with_distractor": lambda e: len(e.target_calls) == 1 and len(e.tools) > 1,
    "refusal": lambda e: not e.target_calls,
}


def build_golden(dev: Sequence[Example], cfg: GoldenConfig) -> list[Example]:
    rng = random.Random(cfg.seed)
    golden: list[Example] = []
    for kind, wanted in KINDS.items():
        pool = sorted((e for e in dev if wanted(e)), key=lambda e: e.id)
        n = getattr(cfg, kind)
        if len(pool) < n:
            raise ValueError(f"dev has only {len(pool)} {kind} examples, need {n}")
        chosen = rng.sample(pool, n)
        golden += sorted(chosen, key=lambda e: e.id)
        logger.info("%s: %d of %d", kind, n, len(pool))
    return golden


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raw = read_yaml(args.config)
    cfg = GoldenConfig.model_validate(raw["golden"])
    dev = read_jsonl(Path(raw["splits_dir"]) / "dev.jsonl")
    write_jsonl(cfg.output, build_golden(dev, cfg))
    logger.info("wrote %s", cfg.output)


if __name__ == "__main__":
    main()

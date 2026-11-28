"""Build the processed dataset on the Mac.

Usage: ``uv run python -m toolsense.data.build --config configs/data.yaml``

Downloads the pinned raw data, converts and filters it, and writes the examples
the filter report, the train/dev/test splits, the tool-to-split assignment
and the split report to ``processed_dir`` (gitignored).
"""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from toolsense.config import load_config
from toolsense.data.config import DataConfig, TokenizerConfig
from toolsense.data.filter import FilterReport, TokenCounter, filter_records
from toolsense.data.load import load_raw
from toolsense.data.split import (
    SPLITS,
    Split,
    SplitReport,
    assign_tools,
    deduplicate_prompts,
    split_examples,
)
from toolsense.schema import Example

logger = logging.getLogger(__name__)


def load_token_counter(cfg: TokenizerConfig, cache_dir: Path) -> TokenCounter:
    """Count tokens with the base model's tokenizer.json (no torch needed)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(
        repo_id=cfg.repo_id, filename="tokenizer.json", revision=cfg.revision, local_dir=cache_dir
    )
    tokenizer = Tokenizer.from_file(path)
    return lambda text: len(tokenizer.encode(text).ids)


def write_jsonl(path: Path, examples: Sequence[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as f:
        return [Example.model_validate_json(line) for line in f if line.strip()]


def write_filter_outputs(out_dir: Path, examples: Sequence[Example], report: FilterReport) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "filtered.jsonl", examples)
    (out_dir / "filter_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    (out_dir / "filter_report.md").write_text(report.to_markdown())


def write_split_outputs(
    out_dir: Path,
    splits: dict[Split, list[Example]],
    assignment: dict[str, Split],
    report: SplitReport,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        write_jsonl(out_dir / f"{split}.jsonl", splits[split])
    (out_dir / "split_assignment.json").write_text(
        json.dumps(dict(sorted(assignment.items())), indent=1) + "\n"
    )
    (out_dir / "split_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    (out_dir / "split_report.md").write_text(report.to_markdown())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, DataConfig)
    records = load_raw(cfg.source, cfg.raw_dir)
    count_tokens = load_token_counter(cfg.tokenizer, cfg.raw_dir.parent / "tokenizer")
    examples, report = filter_records(records, count_tokens, cfg.filter.max_tokens)
    write_filter_outputs(cfg.processed_dir, examples, report)
    logger.info("kept %d of %d examples", report.kept, report.total)

    s = cfg.split
    assignment = assign_tools(
        examples, s.dev_fraction, s.test_fraction, s.seed, s.max_heldout_usage
    )
    splits, split_report = split_examples(examples, assignment, s.seed)
    splits = deduplicate_prompts(splits, s.train_max_per_prompt, split_report)
    write_split_outputs(cfg.processed_dir, splits, assignment, split_report)
    logger.info("split sizes: %s", {k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()

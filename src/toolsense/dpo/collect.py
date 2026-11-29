"""Collect the SFT model's answers on train prompts (M10.1, on Kaggle, a fresh process)::

    !python -m toolsense.dpo.collect --config configs/dpo.yaml --commit $COMMIT [--smoke]

Same prompt, greedy decoding and token limit as every evaluation. The answers go to
``/kaggle/working/outputs/dpo_collect/predictions.jsonl``; the Mac turns the wrong ones into
DPO pairs (``toolsense.dpo.pairs``).
"""

import argparse
import datetime as dt
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from toolsense.config import load_config
from toolsense.data.build import read_jsonl
from toolsense.data.load import sha256_of
from toolsense.dpo.config import DPOConfig
from toolsense.eval_config import EvalConfig
from toolsense.generate import generate_predictions, load_generator
from toolsense.hub import fetch
from toolsense.train.data import smoke_subset

logger = logging.getLogger(__name__)


def run(config_path: str | Path, smoke: bool, git_commit: str, out_dir: Path) -> dict[str, Any]:
    cfg = load_config(config_path, DPOConfig)
    ecfg = load_config(cfg.eval_config, EvalConfig)
    spec = ecfg.models[cfg.sft_model]
    train_file = fetch(cfg.train_data, Path("/kaggle/working/data"))
    n = cfg.collect.smoke_examples if smoke else cfg.collect.examples
    examples = smoke_subset(read_jsonl(train_file), n, cfg.collect.seed)
    render, generate_batch, info = load_generator(spec, ecfg.generation)
    preds = generate_predictions(examples, render, generate_batch, ecfg.generation.batch_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(p.model_dump_json() + "\n")
    meta = {
        "smoke": smoke,
        "git_commit": git_commit,
        "date": dt.date.today().isoformat(),
        "sft_model": cfg.sft_model,
        "model_repo": spec.repo_id,
        "model_revision": spec.revision,
        "examples": len(examples),
        "seed": cfg.collect.seed,
        "train_data": cfg.train_data.model_dump(),
        "train_sha256": sha256_of(train_file),
        "errors": sum(p.error is not None for p in preds),
        **info,
    }
    (out_dir / "collect.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dpo.yaml")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working/outputs/dpo_collect"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    import unsloth  # noqa: F401  (first, so its patches apply before transformers loads)

    print(json.dumps(run(args.config, args.smoke, args.commit, args.out_dir), indent=2))


if __name__ == "__main__":
    main()

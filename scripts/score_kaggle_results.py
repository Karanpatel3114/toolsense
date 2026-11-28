"""Download a notebook's outputs from the private results dataset and score every run.

Usage: ``uv run python scripts/score_kaggle_results.py <commit7>/<notebook>``
e.g. ``uv run python scripts/score_kaggle_results.py 8a004cb/03_baselines``

Each run folder (run.json + predictions.jsonl) is scored with toolsense.evaluate into
eval/results/<date>-<commit>-<model>-<split>/, and a comparison table is printed.
"""

import argparse
import json
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.evaluate import evaluate_run
from toolsense.hub import owner_repo

ROOT = Path(__file__).resolve().parents[1]
HEADLINE = (
    "exact_match",
    "exact_match_calls",
    "refusal_accuracy",
    "false_refusal_rate",
    "valid_json",
    "hallucinated_name_rate",
    "bfcl_ast_mean",
    "bfcl_irrelevance",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="<commit7>/<notebook> inside the results dataset")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "eval.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(args.config, EvalConfig)
    local = ROOT / "eval" / "results" / "tmp" / "kaggle"
    snapshot_download(
        owner_repo(cfg.results_repo),
        repo_type="dataset",
        allow_patterns=[f"{args.path}/*"],
        local_dir=local,
    )
    rows = []
    want_smoke = args.path.endswith("-smoke")
    for run_dir in sorted(p.parent for p in (local / args.path).glob("*/run.json")):
        # A Kaggle session keeps /kaggle/working between runs, so a full upload can also
        # contain the earlier smoke folders; score only the runs of the requested mode.
        if json.loads((run_dir / "run.json").read_text())["smoke"] != want_smoke:
            continue
        out = (ROOT / evaluate_run(run_dir, cfg, args.config)).resolve()
        metrics = json.loads((out / "metrics.json").read_text())["metrics"]
        rows.append((run_dir.name, {k: metrics[k] for k in HEADLINE if k in metrics}))
        print(f"scored {run_dir.name} -> {out.relative_to(ROOT)}")
    for name, metrics in rows:
        cells = ", ".join(
            f"{k} {m['value']:.3f} [{m['low']:.3f}-{m['high']:.3f}] n={m['n']}"
            for k, m in metrics.items()
        )
        print(f"{name}: {cells}")


if __name__ == "__main__":
    main()

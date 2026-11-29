"""Score a full-BFCL run on the BFCL dev subset, from the same generations.

Usage: ``uv run python scripts/derive_bfcl_dev.py eval/results/<date>-<hash>-<model>-bfcl_full``

The baselines answered the full BFCL set (M5); the SFT adapters answer only the seeded dev
subset (60 per category). Filtering the baselines' existing predictions to that subset
gives a like-for-like comparison without new GPU time. The new results folder records
``derived_from`` in its run.json.
"""

import argparse
import json
from pathlib import Path

from toolsense.bfcl import load_bfcl
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.evaluate import evaluate_run

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full_run", type=Path, help="a scored *-bfcl_full results folder")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "eval.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config, EvalConfig)
    info = json.loads((args.full_run / "run.json").read_text())
    if info["split"] != "bfcl_full":
        raise SystemExit(f"{args.full_run} is not a bfcl_full run")
    dev_ids = {item.example.id for item in load_bfcl(cfg.bfcl, "dev")}
    run_dir = ROOT / "eval" / "results" / "tmp" / "derived" / f"{args.full_run.name}-dev"
    run_dir.mkdir(parents=True, exist_ok=False)
    lines = (args.full_run / "predictions.jsonl").read_text().splitlines()
    kept = [line for line in lines if json.loads(line)["id"] in dev_ids]
    if len(kept) != len(dev_ids):
        raise SystemExit(f"found {len(kept)} of {len(dev_ids)} dev predictions")
    (run_dir / "predictions.jsonl").write_text("\n".join(kept) + "\n")
    info |= {"split": "bfcl_dev", "derived_from": args.full_run.name}
    (run_dir / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print("scored", evaluate_run(run_dir, cfg, args.config))


if __name__ == "__main__":
    main()

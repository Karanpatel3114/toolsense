"""Turn the SFT model's collected train answers into DPO pairs and publish them privately.

Usage: ``uv run python scripts/build_dpo_pairs.py <commit7>/10a_dpo_collect [--publish]``

Downloads the 10a outputs from the private results dataset, checks they were made on the
same training file as the local one, builds the pairs (``toolsense.dpo.pairs``), writes
``data/dpo/dpo_pairs.jsonl`` and ``dpo_report.md``, and with ``--publish`` uploads both to
the private dataset and prints the revision to pin in configs/dpo.yaml.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from toolsense.config import load_config
from toolsense.data.build import read_jsonl
from toolsense.data.load import sha256_of
from toolsense.dpo.config import DPOConfig
from toolsense.dpo.pairs import build_pairs, report
from toolsense.eval_config import EvalConfig
from toolsense.evaluate import read_predictions
from toolsense.hub import PublicRepoError, owner_repo

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="<commit7>/10a_dpo_collect inside the results dataset")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "dpo.yaml")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, DPOConfig)
    ecfg = load_config(ROOT / cfg.eval_config, EvalConfig)
    local = ROOT / "eval" / "results" / "tmp" / "kaggle"
    snapshot_download(
        owner_repo(ecfg.results_repo),
        repo_type="dataset",
        allow_patterns=[f"{args.path}/*"],
        local_dir=local,
    )
    run_dir = local / args.path / "dpo_collect"
    meta = json.loads((run_dir / "collect.json").read_text())
    train_file = ROOT / "data" / "augmented" / cfg.train_data.filename
    if sha256_of(train_file) != meta["train_sha256"]:
        raise SystemExit(f"{train_file} differs from the file the answers were collected on")
    examples = {ex.id: ex for ex in read_jsonl(train_file)}
    preds = read_predictions(run_dir / "predictions.jsonl")
    pairs, counts = build_pairs([examples[i] for i in preds], preds)
    out = ROOT / "data" / "dpo"
    out.mkdir(parents=True, exist_ok=True)
    (out / cfg.pairs.filename).write_text("".join(json.dumps(p) + "\n" for p in pairs))
    (out / "dpo_report.md").write_text(report(pairs, counts))
    print(report(pairs, counts))
    if args.publish:
        api = HfApi()
        repo = owner_repo(cfg.pairs.repo)
        if not getattr(api.repo_info(repo, repo_type="dataset"), "private", False):
            raise PublicRepoError(f"{repo} is public; refusing to upload")
        for name in (cfg.pairs.filename, "dpo_report.md"):
            api.upload_file(
                path_or_fileobj=str(out / name),
                path_in_repo=name,
                repo_id=repo,
                repo_type="dataset",
                commit_message=f"DPO pairs from {args.path}",
            )
        print("published; pin this revision in configs/dpo.yaml:", api.dataset_info(repo).sha)


if __name__ == "__main__":
    main()

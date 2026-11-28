"""Publish the processed splits to a PRIVATE Hugging Face dataset repo.

Usage: ``uv run python -m toolsense.data.publish --config configs/data.yaml [--dry-run]``

Needs a Hugging Face login on the Mac (``hf auth login``, done by the owner); the
token is never read or printed by this code. The repo must be private: if it
exists and is public, nothing is uploaded.
"""

import argparse
import json
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from toolsense.config import load_config
from toolsense.data.config import DataConfig

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
CARD_TEMPLATE = ROOT / "docs" / "dataset-card-template.md"
UPLOAD_FILES = (
    "train.jsonl",
    "dev.jsonl",
    "test.jsonl",
    "filter_report.md",
    "filter_report.json",
    "split_report.md",
    "split_report.json",
    "split_assignment.json",
)
AUGMENTED_FILES = (
    "train_plain.jsonl",
    "train_augmented.jsonl",
    "augment_report.md",
    "augment_report.json",
)
AUGMENTATION_PENDING = "Not added yet. Augmented training sets are built in milestone M2."


class PublicRepoError(RuntimeError):
    """Raised when the target dataset repo is public."""


class HubApi(Protocol):
    """The subset of ``huggingface_hub.HfApi`` that publishing uses."""

    def whoami(self) -> dict[str, Any]: ...

    def create_repo(
        self, repo_id: str, *, repo_type: str, private: bool, exist_ok: bool
    ) -> Any: ...

    def repo_info(self, repo_id: str, *, repo_type: str) -> Any: ...

    def upload_folder(
        self, *, repo_id: str, repo_type: str, folder_path: str, commit_message: str
    ) -> Any: ...


def _table(header: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render_card(
    cfg: DataConfig, processed_dir: Path, augmentation: str = AUGMENTATION_PENDING
) -> str:
    """Fill the dataset card template from the saved reports."""
    flt = json.loads((processed_dir / "filter_report.json").read_text())
    spl = json.loads((processed_dir / "split_report.json").read_text())
    filter_rows: list[tuple[object, ...]] = [("raw records", flt["total"])]
    filter_rows += [(f"dropped: {r}", n) for r, n in flt["dropped"].items() if n]
    filter_rows.append(("kept", flt["kept"]))
    split_rows: list[tuple[object, ...]] = [
        (
            s,
            spl["examples"][s],
            spl["with_calls"][s],
            spl["examples"][s] - spl["with_calls"][s],
            spl["tools"][s],
        )
        for s in ("train", "dev", "test")
    ]
    return CARD_TEMPLATE.read_text().format(
        revision=cfg.source.revision,
        filter_table=_table(("Step", "Examples"), filter_rows),
        split_table=_table(
            ("Split", "Examples", "With a call", "With `[]`", "Tool names"), split_rows
        ),
        train_max_per_prompt=cfg.split.train_max_per_prompt,
        seed=spl["seed"],
        augmentation=augmentation,
    )


def augmentation_section(augmented_dir: Path) -> str:
    """Describe the plain and augmented training sets from augment_report.json."""
    rep = json.loads((augmented_dir / "augment_report.json").read_text())
    n = rep["train_size"]
    generated, used = rep["available"], rep["used_in_augmented_set"]
    rows: list[tuple[object, ...]] = [
        (name, generated.get(name, n), used.get(name, 0))
        for name in ("schema", "distractor", "values", "refusal", "original")
    ]
    sets: list[tuple[object, ...]] = [
        (name, n, calls, n - calls) for name, calls in rep["with_calls"].items()
    ]
    return "\n\n".join(
        [
            "Two training sets of the same size as the train split, for the augmentation "
            "ablation: `train_plain.jsonl` (the train split) and `train_augmented.jsonl` "
            f"(half original examples, half augmented). Seed: {rep['seed']}. Augmentations: "
            "schema perturbation (renamed functions and parameters, shuffled tools, reworded "
            "descriptions), distractor tools (look-alike train tools), value swapping (numbers, "
            "dates, places and names changed in both the message and the call), and refusals "
            "(train requests paired with unrelated train tools, target `[]`).",
            _table(("Augmentation", "Generated", "Used in the augmented set"), rows),
            _table(("Set", "Examples", "With a call", "With `[]`"), sets),
        ]
    )


def stage(
    cfg: DataConfig, processed_dir: Path, staging: Path, augmented_dir: Path | None = None
) -> Path:
    """Copy the files to upload, plus the rendered card as README.md, into ``staging``."""
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name in UPLOAD_FILES:
        shutil.copy2(processed_dir / name, staging / name)
    augmentation = AUGMENTATION_PENDING
    if augmented_dir is not None and (augmented_dir / "augment_report.json").is_file():
        for name in AUGMENTED_FILES:
            shutil.copy2(augmented_dir / name, staging / name)
        augmentation = augmentation_section(augmented_dir)
    (staging / "README.md").write_text(render_card(cfg, processed_dir, augmentation))
    return staging


def ensure_private_repo(api: HubApi, repo_id: str) -> None:
    """Create the dataset repo as private, and refuse to continue if it is public."""
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not getattr(api.repo_info(repo_id, repo_type="dataset"), "private", False):
        raise PublicRepoError(f"{repo_id} is public; refusing to upload. Make it private first.")


def publish(api: HubApi, cfg: DataConfig, staging: Path) -> str:
    """Upload the staged folder to ``<user>/<dataset_repo>`` and return the repo id."""
    repo_id = f"{api.whoami()['name']}/{cfg.hub.dataset_repo}"
    ensure_private_repo(api, repo_id)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(staging),
        commit_message=f"Processed data from Glaive v2 @ {cfg.source.revision[:7]}",
    )
    return repo_id


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    parser.add_argument("--dry-run", action="store_true", help="stage files and card only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, DataConfig)
    staging = stage(cfg, cfg.processed_dir, cfg.processed_dir / "hub", args.augmented_dir)
    logger.info("staged %s", staging)
    if args.dry_run:
        return
    from huggingface_hub import HfApi

    repo_id = publish(HfApi(), cfg, staging)
    logger.info("uploaded to private dataset %s", repo_id)


if __name__ == "__main__":
    main()

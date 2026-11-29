"""Push a notebook from notebooks/kaggle/ to the owner's Kaggle account (D-030).

Usage::

    uv run python scripts/kaggle_push.py 01_preflight            # push and run on a T4
    uv run python scripts/kaggle_push.py 01_preflight --no-run   # save only (no GPU used)

The kernel is always private, with a T4 GPU and internet on. The Kaggle username is
read from the official CLI's config at push time, so it is never written into the
repository. Secrets can't be attached from the CLI: attach HF_TOKEN and WANDB_API_KEY
once in the browser (Add-ons -> Secrets) on the kernel this creates.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks" / "kaggle"
ACCELERATOR = "NvidiaTeslaT4"


def kaggle_username() -> str:
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True, check=True)
    match = re.search(r"username:\s*(\S+)", out.stdout)
    if not match or match.group(1) == "None":
        raise SystemExit("Kaggle CLI is not configured; see docs/WORKFLOW.md")
    return match.group(1)


def kernel_slug(name: str) -> str:
    return "toolsense-" + name.replace("_", "-").lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", help="notebook name without .ipynb, e.g. 01_preflight")
    parser.add_argument("--no-run", action="store_true", help="save a version without running")
    parser.add_argument("--timeout", type=int, default=6 * 3600, help="run time limit in seconds")
    args = parser.parse_args()

    source = NOTEBOOKS / f"{args.notebook}.ipynb"
    if not source.is_file():
        raise SystemExit(f"{source} not found")
    slug = kernel_slug(args.notebook)
    metadata = {
        "id": f"{kaggle_username()}/{slug}",
        "title": slug,
        "code_file": source.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copy(source, folder / source.name)
        (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
        cmd = ["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", ACCELERATOR]
        cmd += ["--no-run"] if args.no_run else ["--timeout", str(args.timeout)]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

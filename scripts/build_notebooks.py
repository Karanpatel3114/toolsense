"""Generate the Kaggle notebooks in notebooks/kaggle/ from shared cells.

Usage: ``uv run python scripts/build_notebooks.py --commit <sha>``

Every notebook gets the same header, fail-fast preflight and install cells, so a fix
in one place reaches all of them. ``--commit`` is the toolsense commit the notebooks
install from GitHub; it must already be pushed.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle"
REPO = "https://github.com/Karanpatel3114/toolsense.git"


def preflight(secrets: list[str], need_dataset: bool, min_disk_gb: int) -> str:
    return f"""# Preflight: fails fast (under 2 minutes) with a plain-English message.
import importlib.metadata, os, shutil, subprocess, sys

def fail(message):
    raise SystemExit(f"PREFLIGHT FAILED: {{message}}")

# 1. GPU
try:
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
except FileNotFoundError:
    smi = None
if smi is None or smi.returncode != 0:
    fail("no GPU found. In the notebook settings, set Accelerator to 'GPU T4 x2'.")
print(smi.stdout)
if "T4" not in smi.stdout:
    fail("the GPU is not a T4. In the notebook settings, set Accelerator to 'GPU T4 x2'.")

# 2. Versions (compared with configs/pins.yaml once it exists, M4.4)
print("python", sys.version.split()[0])
for pkg in ["torch", "transformers", "trl", "peft", "bitsandbytes", "datasets", "unsloth"]:
    try:
        print(pkg, importlib.metadata.version(pkg))
    except importlib.metadata.PackageNotFoundError:
        print(pkg, "not installed yet")

# 3. Secrets: must exist; values are never printed
from kaggle_secrets import UserSecretsClient
_client = UserSecretsClient()
for name in {secrets!r}:
    try:
        value = _client.get_secret(name)
    except Exception:
        value = None
    if not value:
        fail(f"secret {{name}} is missing. Add it under Add-ons -> Secrets and attach it to this notebook.")
    os.environ[name] = value
print("secrets present:", {secrets!r})

# 4. Hugging Face Hub over plain HTTPS (importing huggingface_hub here could leave a stale
#    module loaded after the install cell upgrades it): login, base model, private dataset.
import json as _json, urllib.request as _url

def _hub(path):
    req = _url.Request(f"https://huggingface.co/api/{{path}}",
                       headers={{"Authorization": f"Bearer {{os.environ['HF_TOKEN']}}"}})
    with _url.urlopen(req, timeout=30) as r:
        return _json.load(r)

try:
    _user = _hub("whoami-v2")["name"]
    _hub("models/microsoft/Phi-4-mini-instruct/revision/cfbefacb99257ffa30c83adab238a50856ac3083")
except Exception as e:
    fail(f"Hugging Face is not reachable or the token is invalid ({{type(e).__name__}}). Is Internet on?")
print("Hugging Face login and base model: OK")
if {need_dataset!r}:
    try:
        _info = _hub(f"datasets/{{_user}}/toolsense-data")
    except Exception:
        fail("the private dataset toolsense-data was not found under your Hugging Face account (M1.6).")
    if not _info.get("private"):
        fail("the dataset toolsense-data is public; it must stay private until the release.")
    print("private dataset: OK")

# 5. Disk space
free_gb = shutil.disk_usage("/kaggle/working").free / 1e9
if free_gb < {min_disk_gb}:
    fail(f"only {{free_gb:.0f}} GB free in /kaggle/working; need {min_disk_gb} GB.")
print(f"free disk: {{free_gb:.0f}} GB")
print("PREFLIGHT PASSED")
"""


def install(commit: str, extra: str) -> str:
    return f'''# Install toolsense at a pinned commit (and the libraries this job needs).
COMMIT = "{commit}"
!pip install -q "toolsense @ git+{REPO}@{commit}"
{extra}
import toolsense
print("toolsense", toolsense.__version__, "at", COMMIT[:7])
'''


def markdown(text: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip().splitlines(keepends=True),
    }


def code(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True),
    }


def notebook(cells: list[dict[str, object]]) -> dict[str, object]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def preflight_notebook(commit: str) -> dict[str, object]:
    header = """
# 01 Preflight (M4.2)

**Purpose:** check that this Kaggle environment can run ToolSense: a T4 GPU, the
`HF_TOKEN` and `WANDB_API_KEY` secrets, Hugging Face access, and disk space. Then
install `toolsense` at a pinned commit and Unsloth, and record the library versions
that load together. Those versions become `configs/pins.yaml` after the smoke run (M4.4).

- **Inputs:** none (internet on).
- **Outputs:** `/kaggle/working/outputs/versions.json`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secrets `HF_TOKEN` and `WANDB_API_KEY` attached.
- **Time:** about 5 minutes (no training). **GPU hours:** about 0.1.
- There is no smoke switch: this notebook does no training or generation.
"""
    work = """# Record installed versions first, so they are saved even if an import fails below.
import importlib.metadata, json, os, sys, traceback

versions = {"python": sys.version.split()[0], "toolsense_commit": COMMIT, "import_ok": False}
for pkg in ["torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate",
            "datasets", "unsloth", "unsloth_zoo", "xformers", "huggingface_hub"]:
    try:
        versions[pkg] = importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        versions[pkg] = None
os.makedirs("/kaggle/working/outputs", exist_ok=True)

def save():
    with open("/kaggle/working/outputs/versions.json", "w") as f:
        json.dump(versions, f, indent=2)

save()

# Then check that the heavy libraries import together and see the GPU.
try:
    import torch
    versions["cuda"] = torch.version.cuda
    versions["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    from unsloth import FastLanguageModel  # noqa: F401 (import check)
    import trl, peft, transformers, datasets  # noqa: F401
    versions["import_ok"] = torch.cuda.is_available()
except Exception:
    versions["import_error"] = traceback.format_exc()[-2000:]
save()
"""
    summary = """# Summary: report this back to Claude.
print(json.dumps(versions, indent=2))
assert versions["import_ok"], "The libraries did not load together on the GPU; report this output."
print("PREFLIGHT NOTEBOOK DONE")
"""
    return notebook(
        [
            markdown(header),
            code(preflight(["HF_TOKEN", "WANDB_API_KEY"], need_dataset=False, min_disk_gb=10)),
            code(install(commit, "!pip install -q unsloth")),
            code(work),
            code(summary),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="pushed toolsense commit to install")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    notebooks = {"01_preflight.ipynb": preflight_notebook(args.commit)}
    for name, nb in notebooks.items():
        (OUT / name).write_text(json.dumps(nb, indent=1) + "\n")
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()

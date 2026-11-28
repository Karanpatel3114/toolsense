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


def clone_install(commit: str, libs: list[str]) -> str:
    """Clone the repo at a pinned commit (the configs live there) and install from it."""
    pins = " ".join(f'"{lib}"' for lib in libs)
    expected = {lib.split("==")[0]: lib.split("==")[1] for lib in libs} | IMAGE_LIBS
    return f'''# Install toolsense at a pinned commit, with the pinned libraries (configs/pins.yaml).
import os
COMMIT = "{commit}"
!git clone -q {REPO} /kaggle/working/toolsense
%cd /kaggle/working/toolsense
!git checkout -q {commit}
!pip install -q {pins}
!pip install -q .
import importlib.metadata, subprocess, toolsense
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert head == COMMIT, f"checked out {{head[:7]}}, expected {{COMMIT[:7]}}: the git checkout failed"
EXPECTED = {expected!r}
versions = {{pkg: importlib.metadata.version(pkg) for pkg in EXPECTED}}
wrong = {{p: (v, EXPECTED[p]) for p, v in versions.items() if v != EXPECTED[p]}}
assert not wrong, f"library versions differ from the proven set (got, expected): {{wrong}}"
print("toolsense", toolsense.__version__, "at", COMMIT[:7], "| versions OK:", versions)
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


def smoke_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 02 Smoke test (M4.3)

**Purpose:** prove the whole GPU path works before any long run: QLoRA training on a tiny
slice, saving the adapter, reloading it, and generating answers in our prompt format.

- **Inputs:** the private dataset `toolsense-data` (pinned revision in `configs/train_sft.yaml`).
- **Outputs:** `/kaggle/working/outputs/smoke-adapter-dev-smoke/` (`run.json`, `predictions.jsonl`)
  and `/kaggle/working/outputs/smoke_summary.json`. Nothing is pushed to the Hub in smoke mode.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secrets `HF_TOKEN` and `WANDB_API_KEY` attached.
- **Smoke mode (default):** 200 training examples, 20 steps, then 20 dev examples generated.
  About 15-20 minutes, about 0.4 GPU hours. This notebook has no full mode: full training is M6.
"""
    config = """# Config: smoke mode only (this notebook exists to test the pipeline).
SMOKE = True
TRAIN_CONFIG = "configs/train_sft.yaml"
EVAL_CONFIG = "configs/eval.yaml"
assert SMOKE, "02_smoke is smoke-only; full training runs in the M6 SFT notebook."
"""
    train = """# 1. Train a tiny QLoRA adapter (package entry point) and save it locally.
import json, time
from toolsense.train.sft import run as train_sft

t0 = time.time()
train_summary = train_sft(TRAIN_CONFIG, smoke=SMOKE, git_commit=COMMIT)
print(json.dumps(train_summary, indent=2))
"""
    generate = """# 2. Free GPU memory, reload the saved adapter and generate on 20 dev examples.
import gc
import torch
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig, ModelSpec
from pathlib import Path
from toolsense.generate import run_spec

gc.collect()
torch.cuda.empty_cache()
cfg = load_config(EVAL_CONFIG, EvalConfig)
adapter = ModelSpec(repo_id=train_summary["adapter_dir"], revision="main",
                    load_in_4bit=True, max_seq_length=2048)
run_dir = run_spec(cfg, "smoke-adapter", adapter, "dev", smoke=SMOKE,
                   git_commit=COMMIT, hardware="Kaggle T4")
print("wrote", run_dir)
"""
    summary = """# Summary: report this back to Claude.
preds = [json.loads(line) for line in open(run_dir / "predictions.jsonl")]
import math
from toolsense.generate import load_examples
from toolsense.parsing import parse_output

examples = {e.id: e for e in load_examples("dev", cfg, Path("/kaggle/working/data"))}
parsed = [parse_output(p["output"], examples[p["id"]].tools) for p in preds if not p.get("error")]
summary = {
    "train": train_summary,
    "versions": versions,
    "predictions": len(preds),
    "errors": sum(p.get("error") is not None for p in preds),
    "valid_json": sum(r.valid_json for r in parsed),
    "examples": [p["output"][:200] for p in preds[:3]],
    "minutes_total": round((time.time() - t0) / 60, 1),
}
with open("/kaggle/working/outputs/smoke_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
assert summary["errors"] == 0, "Some generations failed; report this output."
assert math.isfinite(train_summary["train_loss"]), "Training loss is not a number (fp16 overflow?)."
assert summary["valid_json"] > 0, "No output parsed as a JSON list of calls; report this output."
print("SMOKE TEST PASSED")
"""
    return notebook(
        [
            markdown(header),
            code(preflight(["HF_TOKEN", "WANDB_API_KEY"], need_dataset=True, min_disk_gb=20)),
            code(clone_install(commit, libs)),
            code(config),
            code(train),
            code(generate),
            code(summary),
        ]
    )


# Library versions proven by the preflight run on a Kaggle T4 (2026-11-28, docs/gpu-ledger.md).
# torch and xformers come with the Kaggle image and Unsloth; they are checked, not reinstalled.
PROVEN_LIBS = [
    "unsloth==2026.11.12",
    "unsloth_zoo==2026.11.12",
    "transformers==5.17.0",
    "trl==1.15.0",
    "peft==0.21.2",
    "bitsandbytes==0.50.2",
    "accelerate==1.15.0",
    "datasets==4.8.5",
]

# Versions that come with the Kaggle image (2026-11-18 environment) and Unsloth's install,
# checked after installing but not reinstalled.
IMAGE_LIBS = {"torch": "2.11.0+cu130", "xformers": "0.0.36", "huggingface_hub": "1.33.0"}

BUILDERS = {
    "01_preflight": lambda commit: preflight_notebook(commit),
    "02_smoke": lambda commit: smoke_notebook(commit, PROVEN_LIBS),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="pushed toolsense commit to install")
    parser.add_argument("--only", nargs="+", choices=sorted(BUILDERS), default=sorted(BUILDERS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        path = OUT / f"{name}.ipynb"
        path.write_text(json.dumps(BUILDERS[name](args.commit), indent=1) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main()

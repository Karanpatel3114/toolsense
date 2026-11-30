"""Generate the Kaggle notebooks in notebooks/kaggle/ from shared cells.

Usage: ``uv run python scripts/build_notebooks.py --commit <sha>``

Every notebook gets the same header, fail-fast preflight and install cells, so a fix
in one place reaches all of them. ``--commit`` is the toolsense commit the notebooks
install from GitHub; it must already be pushed.
"""

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle"
REPO = "https://github.com/Karanpatel3114/toolsense.git"


def preflight(
    secrets: list[str],
    need_dataset: bool,
    min_disk_gb: int,
    min_cache_gb: int = 0,
    extra_models: tuple[tuple[str, str], ...] = (),
    check_image_pins: bool = False,
) -> str:
    image_check = ""
    if check_image_pins:
        image_check = f'''
_expected = {{"python": "{PINS["python"]}", "torch": "{PINS["image"]["torch"]}"}}
_found = {{"python": sys.version.split()[0], "torch": importlib.metadata.version("torch")}}
if _found != _expected:
    fail(f"the Kaggle image changed: found {{_found}}, pinned {{_expected}} (configs/pins.yaml). Set Environment to the pinned date.")
print("image pins OK:", _found)'''
    model_checks = "".join(
        f"""
    _hub("models/{repo}/revision/{revision}")"""
        for repo, revision in extra_models
    )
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
{image_check}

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
    _hub("models/microsoft/Phi-4-mini-instruct/revision/cfbefacb99257ffa30c83adab238a50856ac3083"){model_checks}
except Exception as e:
    fail(f"Hugging Face is not reachable or the token is invalid ({{type(e).__name__}}). Is Internet on?")
print("Hugging Face login and pinned models: OK")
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
cache_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
if cache_gb < {min_cache_gb}:
    fail(f"only {{cache_gb:.0f}} GB free for model downloads; need {min_cache_gb} GB.")
print(f"free space for model downloads: {{cache_gb:.0f}} GB")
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


def baselines_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 03 Baselines (M5.1 to M5.3)

**Purpose:** measure the untouched models before any fine-tuning. Base Phi-4-mini and
Qwen3-8B (the 2x larger reference) answer our dev and test splits and the full BFCL
single-turn set, with the same prompt, greedy decoding and token limit. Each model is
loaded once in 4-bit and answers every set in SPLITS. Scoring happens later on the Mac
(`python -m toolsense.evaluate`).

- **Inputs:** the private dataset `toolsense-data` (pinned revision) and the pinned BFCL wheel.
- **Outputs:** `/kaggle/working/outputs/<model>-<split>[-smoke]/` with `run.json` and
  `predictions.jsonl`, plus `baselines_summary.json`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secrets `HF_TOKEN` and `WANDB_API_KEY` attached.
- **Smoke mode (default):** 20 examples per set and model. About 15-25 minutes (installing and
  downloading Qwen3-8B take most of it), about 0.4 GPU hours. Run it in the editor (Run All).
- **Full mode:** 777 dev + 791 test per model, about 50 minutes in total. Full BFCL (1,240 per
  model) was already run at commit 8a004cb and doesn't use our data, so it is not repeated after
  the D-033 label fix (add "bfcl_full" to SPLITS to run it again, about 1 more hour). Also run with
  Run All in the editor: keep the tab open and the Mac awake (`caffeinate -d` in a terminal).
- Outputs are uploaded to the owner's private dataset `toolsense-results` at the end, so they can
  be scored on the Mac.
- The test split and full BFCL are used here (baseline) and at the final evaluation only.
"""
    config = """# Config: run smoke mode first, always. Set SMOKE = False only after smoke passes.
SMOKE = True
EVAL_CONFIG = "configs/eval.yaml"
MODELS = ["phi4mini_base", "qwen3_8b"]
SPLITS = ["dev", "test"]  # full BFCL: done at 8a004cb (D-033)
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", force=True)
"""
    work = """# Generate: each model is loaded once, answers every split, then is freed.
import gc, json, time, traceback
import torch
from toolsense.generate import run

t0 = time.time()
results = {}
for model in MODELS:
    start = time.time()
    try:
        dirs = run(EVAL_CONFIG, model=model, splits=SPLITS, smoke=SMOKE,
                   git_commit=COMMIT, hardware="Kaggle T4 (1 GPU)",
                   allow_test=True)  # M5 baseline: test and full BFCL are allowed here
        results[model] = {"runs": [str(d) for d in dirs], "minutes": round((time.time() - start) / 60, 1)}
    except Exception:
        results[model] = {"error": traceback.format_exc()[-3000:]}
        print(results[model]["error"])
    gc.collect()
    torch.cuda.empty_cache()
"""
    summary = """# Summary: report this back to Claude.
from pathlib import Path
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.generate import load_examples
from toolsense.parsing import parse_output

cfg = load_config(EVAL_CONFIG, EvalConfig)
Path("/kaggle/working/outputs").mkdir(parents=True, exist_ok=True)
FULL_SIZE = {"dev": 777, "test": 791, "bfcl_full": 1240}
summary = {"smoke": SMOKE, "commit": COMMIT, "versions": versions, "models": {},
           "minutes_total": round((time.time() - t0) / 60, 1)}
for model, result in results.items():
    entry = dict(result)
    for run_dir in map(Path, result.get("runs", [])):
        split = json.loads((run_dir / "run.json").read_text())["split"]
        tools = {e.id: e.tools for e in load_examples(split, cfg, Path("/kaggle/working/data"))}
        preds = [json.loads(line) for line in open(run_dir / "predictions.jsonl")]
        valid = sum(parse_output(p["output"], tools[p["id"]]).valid_json for p in preds if not p.get("error"))
        latencies = [p["latency_s"] for p in preds if p.get("latency_s") is not None]
        entry[split] = {"predictions": len(preds), "errors": sum(bool(p.get("error")) for p in preds),
                        "valid_json": valid,
                        "projected_full_minutes": round(sum(latencies) / max(1, len(latencies)) * FULL_SIZE[split] / 60, 1)}
    entry["projected_full_hours"] = round(sum(
        v["projected_full_minutes"] for v in entry.values() if isinstance(v, dict) and "projected_full_minutes" in v) / 60, 2)
    summary["models"][model] = entry
with open("/kaggle/working/outputs/baselines_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
from toolsense.hub import upload_results
results_path = f"{COMMIT[:7]}/03_baselines{'-smoke' if SMOKE else ''}"
results_repo = upload_results(Path("/kaggle/working/outputs"), cfg.results_repo, results_path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", results_path)
failed = [m for m, r in results.items() if "error" in r]
assert not failed, f"These models failed: {failed}; report this output."
print("BASELINES DONE" + (" (smoke)" if SMOKE else ""))
"""
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN", "WANDB_API_KEY"],
                    need_dataset=True,
                    min_disk_gb=5,
                    min_cache_gb=35,
                    extra_models=(("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),),
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(summary),
        ]
    )


SFT_HEADER = """
# 04 SFT: plain vs augmented (M6.2 to M6.4)

**Purpose:** the augmentation ablation. Train Phi-4-mini with QLoRA twice, on the plain and
on the augmented training set, with the same 1,000 steps, seed and settings (the two configs
differ only in data and run name, which a test enforces). After each run, the new adapter is
evaluated on dev and the BFCL dev subset in the same session. Test is not touched.

- **Inputs:** the private dataset `toolsense-data` (pinned revision).
- **Outputs:** adapters in private Hub repos `toolsense-phi4mini-sft-plain` and
  `-sft-augmented` (checkpoints pushed every 200 steps, so a stopped run resumes), W&B runs,
  and prediction folders uploaded to the private dataset `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secrets `HF_TOKEN` and `WANDB_API_KEY` attached.
- **Smoke mode (default):** 20 steps per variant and 20 dev answers each. About 15 minutes,
  about 0.3 GPU hours.
- **Full mode:** about 1.8 hours of training plus about 20 minutes of evaluation per variant,
  about 4.5 hours in total (under the 6-hour limit). Keep the tab open and the Mac awake.
- **If the tab disconnects:** click Run All again. Training resumes from the last checkpoint
  pushed to the Hub (at most about 22 minutes are lost). If the plain variant had already
  finished, add it to `SKIP` first so it isn't trained and evaluated again.
- Smoke mode also pushes to separate `-smoke` repos and logs to W&B, so every full-mode step
  is tested before the long run.
"""

SFT_VARIANTS = {
    "sft_plain": "configs/train_sft.yaml",
    "sft_augmented": "configs/train_sft_augmented.yaml",
}

RANK_HEADER = """
# 09 LoRA rank study (M9.1)

**Purpose:** how much does the LoRA rank matter? Three QLoRA runs with rank 8, 16 and 32
(alpha = 2 x rank), each 400 steps on the same seeded 6,400-example subset of the plain
training set, with the same seed and settings (the configs differ only in rank, which a test
enforces). Each adapter is evaluated on dev and the BFCL dev subset in a fresh process (D-034).
The runs are grouped as `rank-study` in W&B. Test is not touched.

- **Inputs:** the private dataset `toolsense-data` (pinned revision).
- **Outputs:** adapters in private Hub repos `toolsense-phi4mini-rank8/16/32` (checkpoints every
  100 steps, so a stopped run resumes), W&B runs, and prediction folders uploaded to the
  private dataset `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secrets `HF_TOKEN` and `WANDB_API_KEY` attached.
- **Smoke mode (default):** 20 steps per rank and 20 answers each. About 20 minutes.
- **Full mode:** about 36 minutes of training plus about 8 minutes of evaluation per rank,
  about 2.3 hours in total (about 2.3 GPU hours). Keep the tab open and the Mac awake.
- **If the tab disconnects:** click Run All again; training resumes from the last Hub
  checkpoint. Add ranks that already finished to `SKIP` first.
"""

RANK_VARIANTS = {f"rank{r}": f"configs/rank_study/rank{r}.yaml" for r in (8, 16, 32)}


def sft_notebook(
    commit: str,
    libs: list[str],
    header: str = SFT_HEADER,
    variants: dict[str, str] | None = None,
    results_name: str = "04_sft",
) -> dict[str, object]:
    variants = variants or SFT_VARIANTS
    config = """# Config: run smoke mode first, always. Set SMOKE = False only after smoke passes.
SMOKE = True
VARIANTS = __VARIANTS__
EVAL_CONFIG = "configs/eval.yaml"
EVAL_SPLITS = ["dev", "bfcl_dev"]  # tuning sets only; test waits for the final evaluation
SKIP = set()  # after a disconnect, add variants that already finished, e.g. {"sft_plain"}
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", force=True)
"""
    work = """# Train each variant, then evaluate its adapter on dev and the BFCL dev subset.
import gc, json, subprocess, sys, time, traceback
import torch
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.train.sft import run as train_sft

cfg = load_config(EVAL_CONFIG, EvalConfig)
t0 = time.time()
results = {}
for name, train_config in VARIANTS.items():
    if name in SKIP:
        print("skipping", name)
        continue
    try:
        train_summary = train_sft(train_config, smoke=SMOKE, git_commit=COMMIT)
        gc.collect(); torch.cuda.empty_cache()
        # Evaluate in a FRESH process (D-034): generating in the process that just trained
        # garbled about 30% of names; the same adapter loaded fresh is clean.
        cmd = [sys.executable, "-m", "toolsense.generate", "--model", name, "--commit", COMMIT,
               "--adapter-dir", train_summary["adapter_dir"], "--splits", *EVAL_SPLITS]
        proc = subprocess.run(cmd + (["--smoke"] if SMOKE else []), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"evaluation of {name} failed: {proc.stderr[-3000:]}")
        dirs = [line for line in proc.stdout.splitlines() if line.startswith("/kaggle/")]
        results[name] = {"train": train_summary, "runs": dirs}
    except Exception:
        results[name] = {"error": traceback.format_exc()[-3000:]}
        print(results[name]["error"])
    gc.collect(); torch.cuda.empty_cache()
    print(json.dumps({name: results[name]}, indent=2, default=str))
"""
    summary = """# Summary: report this back to Claude.
import math
from pathlib import Path
from toolsense.generate import load_examples
from toolsense.hub import upload_results
from toolsense.parsing import parse_output

Path("/kaggle/working/outputs").mkdir(parents=True, exist_ok=True)
summary = {"smoke": SMOKE, "commit": COMMIT, "versions": versions, "variants": {},
           "minutes_total": round((time.time() - t0) / 60, 1)}
for name, result in results.items():
    entry = {k: v for k, v in result.items() if k != "runs"}
    for run_dir in map(Path, result.get("runs", [])):
        split = json.loads((run_dir / "run.json").read_text())["split"]
        tools = {e.id: e.tools for e in load_examples(split, cfg, Path("/kaggle/working/data"))}
        preds = [json.loads(line) for line in open(run_dir / "predictions.jsonl")]
        entry[split] = {"predictions": len(preds), "errors": sum(bool(p.get("error")) for p in preds),
                        "valid_json": sum(parse_output(p["output"], tools[p["id"]]).valid_json
                                          for p in preds if not p.get("error"))}
    summary["variants"][name] = entry
with open("/kaggle/working/outputs/sft_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
results_path = f"{COMMIT[:7]}/__RESULTS__{'-smoke' if SMOKE else ''}"
upload_results(Path("/kaggle/working/outputs"), cfg.results_repo, results_path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", results_path)
failed = [n for n, r in results.items() if "error" in r]
assert not failed, f"These variants failed: {failed}; report this output."
bad_loss = [n for n, r in results.items() if not math.isfinite(r["train"]["train_loss"])]
assert not bad_loss, f"Training loss is not a number for {bad_loss}."
print("SFT DONE" + (" (smoke)" if SMOKE else ""))
"""
    config = config.replace("__VARIANTS__", repr(variants))
    summary = summary.replace("__RESULTS__", results_name)
    if results_name != "04_sft":  # name the job in its own files and messages
        first = next(iter(variants))
        config = config.replace('e.g. {"sft_plain"}', f'e.g. {{"{first}"}}')
        summary = summary.replace("sft_summary.json", f"{results_name}_summary.json")
        summary = summary.replace('"SFT DONE"', f'"{results_name.upper()} DONE"')
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN", "WANDB_API_KEY"],
                    need_dataset=True,
                    min_disk_gb=20,
                    min_cache_gb=20,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(summary),
        ]
    )


def diagnose_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 05 Diagnose garbled names (D-034)

**Purpose:** after SFT, about 30% of dev calls had garbled names (`search_ events`,
`calculate_fuel__cost`) that never appear in the training data. This runs the trained plain
adapter on the same 80 dev examples (the longest prompts, where garbling was most common) with
four engines, each in its own process: Unsloth in 4-bit with batches of 8 and of 1, and plain
transformers + PEFT in 4-bit and in fp16. If plain PEFT is clean, the adapters are fine and only
the evaluation engine changes; if every engine garbles, the training must change.

- **Inputs:** the private adapter repo `toolsense-phi4mini-sft-plain`, the dev split.
- **Outputs:** one JSON report per engine, uploaded to the private dataset `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached.
- **Smoke mode:** 16 examples per engine, about 10 minutes. **Full mode:** 80 examples per
  engine, about 20 minutes (the whole notebook is smoke-sized, so it can run in full directly).
"""
    config = """# Config. The whole notebook takes about 20 minutes even in full mode.
SMOKE = False
N = 16 if SMOKE else 80
ADAPTER = "toolsense-phi4mini-sft-plain"
ENGINES = [  # (name, engine, quant, batch)
    ("unsloth_4bit_b8", "unsloth", "4bit", 8),
    ("unsloth_4bit_b1", "unsloth", "4bit", 1),
    ("peft_4bit_b8", "peft", "4bit", 8),
    ("peft_fp16_b8", "peft", "fp16", 8),
]
"""
    work = """# Run each engine in its own process (Unsloth's patches are global to a process).
import json, subprocess, sys, time
from pathlib import Path
out_dir = Path("/kaggle/working/outputs/diagnose")
reports, failures = {}, {}
t0 = time.time()
for name, engine, quant, batch in ENGINES:
    out = out_dir / f"{name}.json"
    cmd = [sys.executable, "-m", "toolsense.diagnose", "--adapter", ADAPTER, "--engine", engine,
           "--quant", quant, "--batch", str(batch), "--n", str(N), "--out", str(out)]
    print("running", name, "...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode == 0 and out.is_file():
        reports[name] = json.loads(out.read_text())["report"]
        print(name, reports[name])
    else:
        failures[name] = proc.stderr[-2000:]
        print(name, "FAILED:", failures[name])
"""
    summary = """# Summary: report this back to Claude.
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.hub import upload_results
summary = {"smoke": SMOKE, "commit": COMMIT, "n": N, "reports": reports,
           "failed": sorted(failures), "minutes_total": round((time.time() - t0) / 60, 1)}
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
for name, r in reports.items():
    print(f"{name:16s} garbled names {r['unknown_name_calls']:3d}/{r['calls']:3d}  "
          f"garbled keys {r['unknown_key_calls']:3d}  exact {r['exact_match']}/{r['examples']}")
cfg = load_config("configs/eval.yaml", EvalConfig)
path = f"{COMMIT[:7]}/05_diagnose{'-smoke' if SMOKE else ''}"
upload_results(Path("/kaggle/working/outputs"), cfg.results_repo, path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", path)
assert not failures, f"These engines failed: {sorted(failures)}; report this output."
print("DIAGNOSE DONE" + (" (smoke)" if SMOKE else ""))
"""
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN"],
                    need_dataset=True,
                    min_disk_gb=10,
                    min_cache_gb=20,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(summary),
        ]
    )


def eval_notebook(
    commit: str,
    libs: list[str],
    header: str | None = None,
    config: str | None = None,
    results_name: str = "06_eval",
    done_text: str = "EVAL DONE",
) -> dict[str, object]:
    header = (
        header
        or """
# 06 Evaluate trained adapters (M6.4)

**Purpose:** score the trained adapters on dev and the BFCL dev subset, each model in its own
fresh process. The SFT notebook evaluated each adapter in the process that had just trained
it, which garbled about 30% of names; the same adapters loaded fresh are clean (D-034).
Test is not touched.

- **Inputs:** adapters pinned in `configs/eval.yaml` (private Hub repos), the dev split, BFCL.
- **Outputs:** one prediction folder per model and split, uploaded to the private dataset
  `toolsense-results`, scored on the Mac.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached.
- **Smoke mode:** 20 answers per split and model, about 8 minutes. **Full mode:** 777 dev + 300
  BFCL answers per model, about 35 minutes.
"""
    )
    config = (
        config
        or """# Config: run smoke mode first for a new notebook; set SMOKE = False after it passes.
SMOKE = True
PLAN = {model: ["dev", "bfcl_dev"] for model in ["sft_plain", "sft_augmented"]}  # no test here
EXTRA_ARGS = []
"""
    )
    work = """# Each model runs in its own process (D-034).
import json, subprocess, sys, time
from pathlib import Path
out_root = Path("/kaggle/working/outputs")
results, failures = {}, {}
t0 = time.time()
for model, splits in PLAN.items():
    print("evaluating", model, "on", splits, "...", flush=True)
    cmd = [sys.executable, "-m", "toolsense.generate", "--model", model, "--commit", COMMIT,
           "--splits", *splits, *EXTRA_ARGS] + (["--smoke"] if SMOKE else [])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / f"{model}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode == 0:
        results[model] = [line for line in proc.stdout.splitlines() if line.startswith("/kaggle/")]
        print(model, "->", results[model])
    else:
        failures[model] = proc.stderr[-3000:]
        print(model, "FAILED:", failures[model])
"""
    summary = """# Summary: report this back to Claude.
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.generate import load_examples
from toolsense.hub import upload_results
from toolsense.parsing import parse_output
cfg = load_config("configs/eval.yaml", EvalConfig)
summary = {"smoke": SMOKE, "commit": COMMIT, "models": {}, "failed": sorted(failures),
           "minutes_total": round((time.time() - t0) / 60, 1)}
for model, dirs in results.items():
    entry = {}
    for run_dir in map(Path, dirs):
        split = json.loads((run_dir / "run.json").read_text())["split"]
        tools = {e.id: e.tools for e in load_examples(split, cfg, Path("/kaggle/working/data"))}
        preds = [json.loads(line) for line in open(run_dir / "predictions.jsonl")]
        parsed = [parse_output(p["output"], tools[p["id"]]) for p in preds if not p.get("error")]
        entry[split] = {"predictions": len(preds), "errors": sum(bool(p.get("error")) for p in preds),
                        "valid_json": sum(r.valid_json for r in parsed),
                        "unknown_names": sum(bool(r.unknown_names) for r in parsed)}
    summary["models"][model] = entry
(out_root / "eval_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
path = f"{COMMIT[:7]}/__RESULTS__{'-smoke' if SMOKE else ''}"
upload_results(out_root, cfg.results_repo, path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", path)
assert not failures, f"These models failed: {sorted(failures)}; report this output."
print("__DONE__" + (" (smoke)" if SMOKE else ""))
"""
    summary = summary.replace("__RESULTS__", results_name).replace("__DONE__", done_text)
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN"],
                    need_dataset=True,
                    min_disk_gb=10,
                    min_cache_gb=20,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(summary),
        ]
    )


FINAL_HEADER = """
# 11 Final evaluation on the held-out sets (M12.1)

**Purpose:** the one-time final evaluation (the test split was last touched at the M5
baseline). Every trained model answers the grouped test split; the production model also
answers the full BFCL set. Base Phi-4-mini and Qwen3-8B already have both from M5. Each model
runs in its own fresh process from a kernel that never trains, loaded from its pinned Hub
revision (D-034, D-038).

- **Inputs:** adapters pinned in `configs/eval.yaml`, the private test split, BFCL.
- **Outputs:** one prediction folder per model and split, uploaded to `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached.
- **Smoke mode (default):** 20 answers per split and model, about 10 minutes. **Full mode:**
  test for each of the three models (about 14 minutes each) and full BFCL (1,240 answers,
  about 35 minutes) for the production model, about 1 hour 20 minutes.
"""

FINAL_CONFIG = """# Config: run smoke mode first; set SMOKE = False after it passes.
SMOKE = True
PRODUCTION = "sft_plain"  # the registry's production model (configs/registry.yaml)
TRAINED = ["sft_plain", "sft_augmented", "dpo"]  # every trained system in the comparison
PLAN = {m: ["test", "bfcl_full"] if m == PRODUCTION else ["test"] for m in TRAINED}
EXTRA_ARGS = ["--allow-test"]  # M12 only (docs/eval-plan.md)
"""


def gguf_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 07 Merge the adapter and export GGUF (M7.1)

**Purpose:** turn the chosen adapter (`configs/release.yaml`) into small files that run on a
laptop CPU. The adapter is merged into Phi-4-mini in fp16 (transformers + PEFT), converted with
llama.cpp's converter at a pinned commit, quantized to Q4_K_M and Q8_0 with the prebuilt
llama.cpp binary (sha256-checked), and served with `llama-server` on the CPU to answer dev
examples as a sanity check. The GGUF files go to the owner's private model repo.

- **Inputs:** the adapter pinned in `configs/eval.yaml`, the dev split, llama.cpp b12373.
- **Outputs:** `toolsense-phi4mini-Q4_K_M.gguf` and `-Q8_0.gguf` in the private repo
  `toolsense-phi4mini-gguf`; a summary uploaded to the private dataset `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached.
- **Smoke mode (default):** Q4_K_M only, 5 sanity answers, uploaded to a separate `-smoke`
  repo, and a 20-example re-check. About 25 minutes. **Full mode:** both files, 30 CPU sanity
  answers, then the fresh Q4_K_M file re-checked on all of dev and BFCL dev on the GPU
  (unconstrained and constrained). About 45 minutes, about 0.75 GPU hours.
"""
    config = """# Config: run smoke mode first; set SMOKE = False after it passes.
SMOKE = True
"""
    work = """# Export (the output streams below; a failure stops with the step that broke).
!python -m toolsense.export --config configs/release.yaml --commit {COMMIT} {"--smoke" if SMOKE else ""}
assert _exit_code == 0, "The export failed; report the error above to Claude."
"""
    check = """# Re-check the fresh Q4_K_M file on dev and BFCL dev on the GPU, unconstrained and
# constrained (toolsense.studies, without the CPU timing measured in 08).
import json
from pathlib import Path
REVISION = json.loads(Path("/kaggle/working/outputs/export_summary.json").read_text())["hub_revision"]
!python -m toolsense.studies --config configs/studies.yaml --commit {COMMIT} --quantizations Q4_K_M --gguf-revision {REVISION} --no-cpu --out-root /kaggle/working/outputs/check {"--smoke" if SMOKE else ""}
check_exit_code = _exit_code
"""
    summary = """# Summary: report this back to Claude.
import json
from pathlib import Path
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.hub import upload_results
out = Path("/kaggle/working/outputs")
summary = json.loads((out / "export_summary.json").read_text())
print(json.dumps(summary, indent=2))
check_file = out / "check" / "studies_summary.json"
if check_file.is_file():
    print(json.dumps(json.loads(check_file.read_text())["gpu"], indent=2))
cfg = load_config("configs/eval.yaml", EvalConfig)
path = f"{COMMIT[:7]}/07_gguf{'-smoke' if SMOKE else ''}"
upload_results(out, cfg.results_repo, path)
print("uploaded the outputs to the private dataset", cfg.results_repo, "at", path)
assert check_exit_code == 0, "The Q4_K_M re-check failed; report the error above (outputs uploaded)."
print("GGUF DONE" + (" (smoke)" if SMOKE else ""))
"""
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN"],
                    need_dataset=True,
                    min_disk_gb=10,
                    min_cache_gb=40,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(check),
            code(summary),
        ]
    )


def studies_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 08 Constrained decoding and quantization study (M8)

**Purpose:** measure what constrained decoding and quantization do to the shipped model. Each
GGUF file (F16, Q8_0, Q4_K_M) answers dev and the BFCL dev subset on the T4 through llama.cpp's
CUDA build, once unconstrained and once constrained by each example's JSON schema (as the API
does). Then the CPU build measures latency and peak memory, one request at a time, as a laptop
would serve it. Test is not touched.

- **Inputs:** the GGUF files in the private repo (pinned revision), the adapter (to rebuild F16),
  the dev split, BFCL, llama.cpp b12373 (CPU and CUDA 12.8 builds, sha256-checked).
- **Outputs:** one prediction folder per file, mode and split, plus `studies_summary.json`,
  uploaded to the private dataset `toolsense-results` and scored on the Mac.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached.
- **Smoke mode (default):** Q4_K_M only, 20 answers per split and mode. About 15 minutes, or
  about 30 if llama.cpp must be compiled for the T4 (the prebuilt CUDA build needs a newer
  system library than some images have); the notebook checks this in its first minutes. **Full mode:** all three files, 777 dev + 300 BFCL answers per file and
  mode, plus the CPU measurements. About 1.5 hours, about 1.5 GPU hours.
"""
    config = """# Config: run smoke mode first; set SMOKE = False after it passes.
SMOKE = True
"""
    work = """# Run the study (progress streams below). The next cell uploads whatever finished,
# even if this step failed, so a late failure doesn't lose the earlier results.
!python -m toolsense.studies --config configs/studies.yaml --commit {COMMIT} {"--smoke" if SMOKE else ""}
study_exit_code = _exit_code
"""
    summary = """# Summary: report this back to Claude.
import json
from pathlib import Path
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.hub import upload_results
out = Path("/kaggle/working/outputs")
out.mkdir(parents=True, exist_ok=True)
if (out / "studies_summary.json").is_file():
    print(json.dumps(json.loads((out / "studies_summary.json").read_text()), indent=2))
cfg = load_config("configs/eval.yaml", EvalConfig)
path = f"{COMMIT[:7]}/08_studies{'-smoke' if SMOKE else ''}"
upload_results(out, cfg.results_repo, path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", path)
assert study_exit_code == 0, "The study failed; report the error above (outputs so far were uploaded)."
print("STUDIES DONE" + (" (smoke)" if SMOKE else ""))
"""
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN"],
                    need_dataset=True,
                    min_disk_gb=10,
                    min_cache_gb=40,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(summary),
        ]
    )


def merge_check_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 08b Merge check (M8)

**Purpose:** the GGUF files scored about 73% on dev against 90% for the adapter, almost all of
it on refusals, and even the F16 file did. This checks where the behaviour is lost. The shipped
adapter answers the same 200 dev examples (100 refusals, 100 calls) four ways, each in its own
process: on the 4-bit base (as trained and evaluated), on the fp16 base unmerged, merged into
the fp16 base (what the first export did), and merged by Unsloth into the de-quantized 4-bit
base (`merged_16bit`).

- **Inputs:** the private adapter `toolsense-phi4mini-sft-plain` (pinned), the dev split.
- **Outputs:** one JSON report per way, uploaded to the private dataset `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached.
- **About 20 minutes** in total (it is already smoke-sized, so it runs in full directly).
"""
    config = """# Config. The whole notebook takes about 20 minutes.
N = 200  # 100 refusal and 100 call examples from dev, in order
MERGED_DIR = "/tmp/unsloth-merged"
COMMON = ["--select", "mixed", "--n", str(N), "--batch", "8"]
STEPS = [  # (name, arguments); a step without --out only prepares files
    ("peft_4bit", ["--engine", "peft", "--quant", "4bit"]),
    ("peft_fp16", ["--engine", "peft", "--quant", "fp16"]),
    ("merged_fp16", ["--engine", "merged_fp16", "--quant", "fp16"]),
    ("save_unsloth_merged", ["--save-unsloth-merged", MERGED_DIR]),
    ("unsloth_merged16", ["--engine", "dir", "--model-dir", MERGED_DIR]),
]
"""
    work = """# Each step runs in its own process.
import json, subprocess, sys, time
from pathlib import Path
out_dir = Path("/kaggle/working/outputs/merge_check")
out_dir.mkdir(parents=True, exist_ok=True)
reports, failures = {}, {}
t0 = time.time()
for name, args in STEPS:
    print("running", name, "...", flush=True)
    out = out_dir / f"{name}.json"
    cmd = [sys.executable, "-m", "toolsense.diagnose", *args]
    if not name.startswith("save_"):
        cmd += [*COMMON, "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    (out_dir / f"{name}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        failures[name] = proc.stderr[-2000:]
        print(name, "FAILED:", failures[name])
    elif out.is_file():
        reports[name] = json.loads(out.read_text())["report"]
"""
    summary = """# Summary: report this back to Claude.
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.hub import upload_results
summary = {"commit": COMMIT, "n": N, "reports": reports, "failed": sorted(failures),
           "minutes_total": round((time.time() - t0) / 60, 1)}
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
for name, r in reports.items():
    print(f"{name:18s} refusals {r['correct_refusals']:3d}/{r['refusal_examples']:3d}  "
          f"exact {r['exact_match']:3d}/{r['examples']}  valid {r['valid_json']}")
cfg = load_config("configs/eval.yaml", EvalConfig)
path = f"{COMMIT[:7]}/08b_merge_check"
upload_results(Path("/kaggle/working/outputs"), cfg.results_repo, path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", path)
assert not failures, f"These steps failed: {sorted(failures)}; report this output."
print("MERGE CHECK DONE")
"""
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN"],
                    need_dataset=True,
                    min_disk_gb=10,
                    min_cache_gb=30,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(summary),
        ]
    )


def dpo_collect_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 10a DPO: collect the SFT model's answers on train prompts (M10.1)

**Purpose:** the shipped SFT adapter answers a seeded sample of 6,000 training prompts with the
same prompt and greedy decoding as every evaluation. The Mac turns its wrong answers into DPO
pairs (gold = chosen, its own answer = rejected). Train prompts only; dev and test are not used.

- **Inputs:** the adapter pinned in `configs/eval.yaml`, the private training set.
- **Outputs:** `dpo_collect/predictions.jsonl` and `collect.json`, uploaded to the private
  dataset `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secret `HF_TOKEN` attached.
- **Also:** re-evaluates the three rank-study adapters on dev and BFCL dev (D-038).
- **Smoke mode (default):** 40 prompts and 20 answers per rank and split, about 15 minutes.
  **Full mode:** 6,000 prompts plus 3 x 1,077 rank answers, about 2 hours 30 minutes.
"""
    config = """# Config: run smoke mode first; set SMOKE = False after it passes.
SMOKE = True
"""
    work = """# Collect in a fresh process (D-034).
!python -m toolsense.dpo.collect --config configs/dpo.yaml --commit {COMMIT} {"--smoke" if SMOKE else ""}
collect_exit_code = _exit_code
"""
    rank_eval = """# Rank study re-evaluation (D-038): the three rank adapters, pinned in configs/eval.yaml,
# on dev and BFCL dev, each in its own fresh process. This kernel never trains, unlike 09's.
rank_exit_codes = {}
for rank in ["rank8", "rank16", "rank32"]:
    !python -m toolsense.generate --model {rank} --commit {COMMIT} --splits dev bfcl_dev {"--smoke" if SMOKE else ""}
    rank_exit_codes[rank] = _exit_code
print(rank_exit_codes)
"""
    summary = """# Summary: report this back to Claude.
import json
from pathlib import Path
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.hub import upload_results
out = Path("/kaggle/working/outputs")
meta = out / "dpo_collect" / "collect.json"
if meta.is_file():
    print(meta.read_text())
cfg = load_config("configs/eval.yaml", EvalConfig)
path = f"{COMMIT[:7]}/10a_dpo_collect{'-smoke' if SMOKE else ''}"
upload_results(out, cfg.results_repo, path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", path)
assert collect_exit_code == 0, "Collection failed; report the error above."
assert not any(rank_exit_codes.values()), f"A rank evaluation failed: {rank_exit_codes}"
print("DPO COLLECT DONE" + (" (smoke)" if SMOKE else ""))
"""
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN"],
                    need_dataset=True,
                    min_disk_gb=10,
                    min_cache_gb=20,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(rank_eval),
            code(summary),
        ]
    )


def dpo_train_notebook(commit: str, libs: list[str]) -> dict[str, object]:
    header = """
# 10b DPO: train on the SFT model's mistakes and compare on dev (M10.3, M10.4)

**Purpose:** DPO starting from the shipped SFT adapter, with the same adapter frozen as the
reference, on the pairs built from its own wrong answers (gold = chosen, its answer = rejected).
Then the DPO adapter answers dev and the BFCL dev subset in a fresh process (D-034), to compare
with SFT. Test is not touched.

- **Inputs:** the SFT adapter (pinned), the private DPO pairs (pinned in `configs/dpo.yaml`).
- **Outputs:** the adapter in the private repo `toolsense-phi4mini-dpo` (checkpoints pushed, so a
  stopped run resumes), a W&B run, and prediction folders uploaded to `toolsense-results`.
- **Settings:** Accelerator *GPU T4 x2*, Internet *on*, secrets `HF_TOKEN` and `WANDB_API_KEY` attached.
- **Smoke mode (default):** 32 pairs, 4 steps, 20 answers per split. About 15 minutes.
  **Full mode:** three epochs over the 256 pairs (48 steps) plus evaluation, about 1 hour.
"""
    config = """# Config: run smoke mode first; set SMOKE = False after it passes.
SMOKE = True
EVAL_SPLITS = ["dev", "bfcl_dev"]  # tuning sets only; test waits for the final evaluation
"""
    work = """# Train in one fresh process, evaluate in another (D-034).
import json
from pathlib import Path
!python -m toolsense.dpo.train --config configs/dpo.yaml --commit {COMMIT} {"--smoke" if SMOKE else ""}
train_exit_code = _exit_code
eval_exit_code = None
if train_exit_code == 0:
    # From the Hub at the pushed revision, never the training folder (D-038).
    trained = json.loads(Path("/kaggle/working/outputs/dpo_train.json").read_text())
    REPO, REV = trained["hub_repo"], trained["hub_revision"]
    !python -m toolsense.generate --model dpo --commit {COMMIT} --adapter-repo {REPO} --adapter-revision {REV} --splits {" ".join(EVAL_SPLITS)} {"--smoke" if SMOKE else ""}
    eval_exit_code = _exit_code
"""
    summary = """# Summary: report this back to Claude.
from toolsense.config import load_config
from toolsense.eval_config import EvalConfig
from toolsense.hub import upload_results
out = Path("/kaggle/working/outputs")
if (out / "dpo_train.json").is_file():
    print((out / "dpo_train.json").read_text())
cfg = load_config("configs/eval.yaml", EvalConfig)
path = f"{COMMIT[:7]}/10b_dpo_train{'-smoke' if SMOKE else ''}"
upload_results(out, cfg.results_repo, path)
print("uploaded outputs to the private dataset", cfg.results_repo, "at", path)
assert train_exit_code == 0 and eval_exit_code == 0, "Training or evaluation failed; report the error above."
print("DPO DONE" + (" (smoke)" if SMOKE else ""))
"""
    return notebook(
        [
            markdown(header),
            code(
                preflight(
                    ["HF_TOKEN", "WANDB_API_KEY"],
                    need_dataset=True,
                    min_disk_gb=20,
                    min_cache_gb=20,
                    check_image_pins=True,
                )
            ),
            code(clone_install(commit, libs)),
            code(config),
            code(work),
            code(summary),
        ]
    )


# Library versions proven on a Kaggle T4 (configs/pins.yaml, the single source of truth).
PINS = yaml.safe_load((ROOT / "configs" / "pins.yaml").read_text())
PROVEN_LIBS = [f"{name}=={version}" for name, version in PINS["install"].items()]
IMAGE_LIBS: dict[str, str] = dict(PINS["image"])

BUILDERS = {
    "01_preflight": lambda commit: preflight_notebook(commit),
    "02_smoke": lambda commit: smoke_notebook(commit, PROVEN_LIBS),
    "03_baselines": lambda commit: baselines_notebook(commit, PROVEN_LIBS),
    "04_sft": lambda commit: sft_notebook(commit, PROVEN_LIBS),
    "09_rank_study": lambda commit: sft_notebook(
        commit, PROVEN_LIBS, RANK_HEADER, RANK_VARIANTS, "09_rank_study"
    ),
    "05_diagnose": lambda commit: diagnose_notebook(commit, PROVEN_LIBS),
    "06_eval": lambda commit: eval_notebook(commit, PROVEN_LIBS),
    "11_final_eval": lambda commit: eval_notebook(
        commit, PROVEN_LIBS, FINAL_HEADER, FINAL_CONFIG, "11_final_eval", "FINAL EVAL DONE"
    ),
    "07_gguf": lambda commit: gguf_notebook(commit, PROVEN_LIBS),
    "08_studies": lambda commit: studies_notebook(commit, PROVEN_LIBS),
    "08b_merge_check": lambda commit: merge_check_notebook(commit, PROVEN_LIBS),
    "10a_dpo_collect": lambda commit: dpo_collect_notebook(commit, PROVEN_LIBS),
    "10b_dpo_train": lambda commit: dpo_train_notebook(commit, PROVEN_LIBS),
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

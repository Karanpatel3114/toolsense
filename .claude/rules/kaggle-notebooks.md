---
paths:
  - "notebooks/**"
  - "configs/**"
  - "src/toolsense/train/**"
  - "src/toolsense/dpo/**"
---
# Kaggle notebook rules

The last project's Kaggle runs failed and cost days. These rules exist so that never happens again.

## How notebooks are run
- Claude writes each notebook in `notebooks/kaggle/<NN>_<name>.ipynb`. Either the owner imports it into Kaggle in the browser and clicks **Run All** (docs/WORKFLOW.md), or, with the owner's approval (2026-11-28, D-030), Claude pushes and runs it with the official `kaggle` CLI using the owner's own API token, which Claude never reads. Secrets can't be attached from the CLI: the owner attaches `HF_TOKEN` and `WANDB_API_KEY` once per notebook in the browser.
- **Runs use Run All in the editor only** (owner decision 2026-11-28, D-032): background versions sat in Kaggle's queue for an hour. For long runs, the tab stays open and the Mac stays awake (`caffeinate -d`). Notebooks upload their outputs to the owner's private `toolsense-results` dataset so Claude can score them on the Mac.
- One notebook does one job. Notebooks call `toolsense` package functions; the logic lives in the package, where it's tested.
- Kaggle settings for GPU notebooks: accelerator **GPU T4 x2** (training uses one GPU), **Internet on**, secrets `HF_TOKEN` and `WANDB_API_KEY` attached under Add-ons → Secrets.

## Every notebook has the same structure
1. **Preflight cell (fails fast, under 2 minutes):**
   - print `nvidia-smi` and stop with a clear message if no GPU is found
   - print Python, torch, CUDA, transformers, unsloth, trl and peft versions, and stop if they differ from the pinned versions in `configs/pins.yaml`
   - check that each required secret exists, without printing it
   - check that the Hugging Face dataset and model repos are reachable
   - check free disk space
2. **Install cell:** install the `toolsense` package from GitHub at a pinned commit, and libraries at the versions in `configs/pins.yaml`.
3. **Config cell:** a single `SMOKE = True/False` switch. Smoke mode uses about 200 examples and 20 steps and must finish in under 20 minutes. Run smoke mode first, always, for every new or changed notebook.
4. **Work cell(s):** call one package entry point with a config file.
5. **Save cell:** write small results (metrics JSON, predictions JSONL, logs) to `/kaggle/working/outputs/`, and push adapters or GGUF files to the Hugging Face Hub (private repos).

## Training safety
- T4s have no bf16: use fp16, 4-bit NF4 QLoRA through Unsloth, gradient checkpointing, and a sequence length set in config (start at 1,024 tokens).
- Save a checkpoint every 30 minutes (or every N steps from config) to `/kaggle/working/checkpoints/` and push it to the Hub, so a stopped session can resume with `resume_from_checkpoint`.
- Every full run must be estimated to finish in under 6 hours (Kaggle sessions end at 12).
- Log every run to Weights & Biases with the git commit, config and seed.

## Version pinning
- In M4, the smoke notebook finds a set of library versions that works on Kaggle's T4. Those exact versions go into `configs/pins.yaml`, and every later notebook uses them. Never install unpinned versions after M4.

## Before the owner runs any notebook
- Run the `notebook-checker` subagent and fix everything it flags.
- Tell the owner: what it does, smoke or full mode, expected time, GPU hours, and what to check when it finishes.

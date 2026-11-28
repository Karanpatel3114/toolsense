---
name: kaggle-notebook
description: Write or update a ToolSense Kaggle notebook for a GPU job (preflight, smoke test, baselines, SFT, DPO collection or training, evaluation, GGUF conversion, quantization study) following the fail-fast structure, get it checked, and give the owner exact browser steps to run it in smoke mode first. Use this for any task that needs a GPU or Kaggle, whenever the owner mentions Kaggle, a notebook, training, fine-tuning or evaluation runs, and never run such work on the owner's Mac.
---

# Kaggle notebook

Follow `.claude/rules/kaggle-notebooks.md` exactly. The goal: problems show up in the first 2 minutes (preflight) or the first 20 minutes (smoke mode), never hours into a run.

## Writing the notebook
1. Name it `notebooks/kaggle/<NN>_<job>.ipynb` (for example `06_sft_augmented.ipynb`).
2. Cells, in order:
   1. **Markdown header:** purpose, inputs, outputs, expected time in smoke and full mode, GPU hours.
   2. **Preflight:** GPU check, versions against `configs/pins.yaml`, secrets present (never printed), Hub repos reachable, disk space. Stop with a plain-English message on any failure.
   3. **Install:** `toolsense` from GitHub at the current pinned commit, and libraries at pinned versions.
   4. **Config:** `SMOKE = True` by default, plus the config file to use.
   5. **Work:** one call to a package entry point (for example `toolsense.train.sft.run(config, smoke=SMOKE)`).
   6. **Save:** small results to `/kaggle/working/outputs/`, and weights to the Hub (private).
   7. **Summary:** print what to report back to Claude (metrics, run time, the W&B run link).
3. The package code must already exist, be tested and be committed at the pinned commit before the notebook is handed over.

## Before handing it to the owner
1. Run the `notebook-checker` subagent and fix everything it flags.
2. Commit the notebook with `commit-step`.
3. Give the owner these steps:
   1. In Kaggle: **Create → New Notebook → File → Import Notebook**, and upload `notebooks/kaggle/<file>.ipynb` from the project folder.
   2. In the right panel, set **Accelerator: GPU T4 x2** and **Internet: On**.
   3. **Add-ons → Secrets:** make sure `HF_TOKEN` and `WANDB_API_KEY` are attached to this notebook.
   4. Leave `SMOKE = True` and click **Run All**. The expected time is <X> minutes.
   5. When it finishes, copy the summary cell's output, or download `outputs/` from the Output panel, and paste or tell Claude.
   6. Only after the smoke run passes: set `SMOKE = False` and click **Run All** again. The expected time is <Y> hours.
4. Add a line to docs/gpu-ledger.md for each run.

## If it fails
Use the `kaggle-debug` skill. Never retry a full run before the smoke run passes.

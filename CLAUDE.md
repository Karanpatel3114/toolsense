# ToolSense

Project memory for Claude Code. Read this at the start of every session.

## What we are building (plain language first)

Every AI agent depends on one skill: turning a request into the right tool call, for example `get_order(order_id="A123")`, and knowing when **not** to call a tool at all. Big API models do this well but cost money per call. **ToolSense fine-tunes a small open model, Microsoft's Phi-4-mini (3.8B, MIT license), with QLoRA so it makes reliable tool calls cheaply and privately on ordinary hardware.** Phi-4-mini's own model card says it can sometimes hallucinate function names, so reducing that is a headline goal.

Technically:
- **Training:** supervised fine-tuning with QLoRA (Unsloth) on filtered Glaive function-calling v2 data, with four code-based augmentations, then DPO on the model's own mistakes.
- **Evaluation:** the Berkeley Function Calling Leaderboard (BFCL) and our own held-out test set, against the base model and a 2× larger model (Qwen3-8B), with confidence intervals.
- **Serving:** a 4-bit GGUF behind FastAPI with schema-constrained output, and a Gradio demo on a free Hugging Face ZeroGPU Space.
- **MLOps:** Langfuse tracing over OpenTelemetry, a PSI drift monitor, a CI evaluation gate, Weights & Biases, an MLflow model registry, and dataset and model cards.

Owner: Karan Patel. A portfolio project for ML and AI engineering roles. It must be finished end to end, so **core milestones come first and extras come after**. A finished core beats an unfinished everything.

## The three golden rules

1. **Free only, no hidden charges.** Kaggle, Hugging Face, Weights & Biases, Langfuse Hobby, GitHub Actions on a public repo. Never add a payment method, upgrade a plan, or use a paid API (.claude/rules/costs-and-licenses.md).
2. **Legal peace of mind.** Only MIT, Apache 2.0 or similar permissive inputs, credited properly. No closed-model outputs anywhere (.claude/rules/costs-and-licenses.md).
3. **No laptop compute, no wasted GPU.** The Mac runs Claude Code, git, tests and light data processing. All GPU work runs in Kaggle notebooks (run in the browser by the owner, or pushed by Claude with the official Kaggle CLI, D-030), each one preflighted and smoke-tested first (.claude/rules/kaggle-notebooks.md).

## Documents

- Spec: @docs/SPEC.md
- Plan and task list: docs/PLAN.md (read it at the start of each session)
- Data, splits, augmentation and licenses: docs/data.md
- Evaluation plan: docs/eval-plan.md
- Decision log: docs/decisions.md
- Owner's workflow, including how to run Kaggle notebooks: docs/WORKFLOW.md
- GPU-hours ledger: docs/gpu-ledger.md

## How to work here

1. Work on one task at a time from docs/PLAN.md, in order. Use the `next-task` skill.
2. Plan before you code: say which files change, which tests you add, **where it runs (Mac or a Kaggle notebook)**, the estimated GPU hours, and the commit message. For tasks that touch splits, the evaluation, training configs or the test set, wait for the owner's OK.
3. Explain every change in plain language first, then the technical detail. The owner must be able to explain every line in an interview.
4. Keep it simple: the smallest change that completes the task. No speculative features.
5. One task = one commit. Run `verify` before every commit, then `commit-step`.
6. Record every choice with real alternatives in docs/decisions.md.
7. Never start an extra milestone (M8 onward) before the core (M0 to M7) is finished and released as v0.1.

## Non-negotiables

- **The test split is touched only at the M5 baseline and the final evaluation (M12).** All tuning happens on dev.
- **Splits are grouped by tool name,** so the same tool never appears in both train and test (docs/data.md, D-020).
- **Every model is evaluated with the same prompt format, inputs and metric code.** Failures (invalid JSON, crashes, timeouts) count as wrong.
- **Every Kaggle notebook** passes the `notebook-checker` subagent, starts with a preflight cell, supports a smoke mode, and checkpoints.
- **Secrets** (Hugging Face, Weights & Biases, Langfuse, kaggle.json) never enter the repo. No weights, adapters, GGUF files or raw data in git.
- **Tests** run offline on the Mac in under 60 seconds.

## Repo map

```
src/toolsense/    Python package: data, augment, prompting, parsing, metrics, bfcl, train, dpo, evaluate, serve, monitor, registry
tests/            pytest, one test file per module
configs/          YAML configs for data, augmentation, training, DPO and evaluation
notebooks/kaggle/ one notebook per GPU job (preflight, smoke, baseline, SFT, DPO, eval, GGUF, quantization)
app/              FastAPI service, Gradio demo (the Space), Dockerfile for running the API locally
ci/               golden set and the CI evaluation-gate script
eval/             results/ written by the run-eval skill
docs/             spec, plan, data, eval plan, decisions, workflow, ledger, cards
.claude/          rules, skills, subagents, settings
```

## Commands

Fill these in during M0 and keep them accurate.

- Setup: `uv sync`
- Checks: `uv run ruff check . && uv run ruff format --check . && uv run mypy src/toolsense && uv run pytest -q`
- Build data (Mac): `uv run python -m toolsense.data.build --config configs/data.yaml`
- Augment (Mac): `uv run python -m toolsense.augment --config configs/augment.yaml`
- Score downloaded predictions (Mac): `uv run python -m toolsense.evaluate --run eval/results/tmp/<run>`
- Run the demo locally (light; uses the fake model unless a GGUF path is set): `uv run python app/app.py`

## Git

Small conventional commits, one per task, checks green, the owner approves each commit, push after every commit, one branch and pull request per milestone, merge without squashing, never force-push or rewrite history, no Co-Authored-By trailers (.claude/rules/git-commits.md).

## Skills and subagents

- Skills: `next-task`, `verify`, `commit-step`, `kaggle-notebook`, `kaggle-debug`, `augment-data`, `run-eval`, `model-release`.
- Subagents: `notebook-checker` (before the owner runs any Kaggle notebook), `code-reviewer` (before each milestone pull request), `test-writer` (new modules), `experiment-auditor` (before training runs and after evaluations).

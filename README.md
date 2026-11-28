# ToolSense

**Fine-tuning a small open model to make reliable tool calls, cheaply and privately.**

AI agents depend on one skill: turning a request into the right tool call, such as
`get_order(order_id="A123")`, and knowing when *not* to call a tool at all. Large API
models do this well but cost money per call. ToolSense fine-tunes Microsoft's
**Phi-4-mini** (3.8B parameters, MIT license) with QLoRA so it calls tools reliably on
ordinary hardware, with a focus on reducing hallucinated function names and handling
refusals.

> **Status:** work in progress. Results will appear here as the milestones in
> [docs/PLAN.md](docs/PLAN.md) are completed.

## What it does

- **Input:** a list of tools (JSON schemas) and a user message.
- **Output:** a JSON array of tool calls, `[{"name": ..., "arguments": {...}}]`, or `[]`
  when no tool fits.
- Every output is checked: valid JSON, the function exists, and the arguments match the schema.

## How it works

1. **Data:** Glaive function-calling v2, converted, filtered and split by tool name so no
   tool schema appears in both training and test data.
2. **Augmentation:** four code-only augmentations (schema perturbation, distractor tools,
   value swapping, refusal examples).
3. **Training:** QLoRA supervised fine-tuning with Unsloth on a free Kaggle T4, then DPO on
   the model's own mistakes.
4. **Evaluation:** the Berkeley Function Calling Leaderboard (BFCL) and a held-out test set,
   against the base model and Qwen3-8B, with 95% bootstrap confidence intervals.
5. **Serving:** a 4-bit GGUF behind FastAPI with schema-constrained output, and a Gradio
   demo on a free Hugging Face ZeroGPU Space.

## Results

*Coming after the baseline (M5) and fine-tuning (M6) milestones.*

## Quickstart (development)

```bash
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy src/toolsense && uv run pytest -q
```

GPU work runs only in Kaggle notebooks (`notebooks/kaggle/`), never on a laptop.
See [docs/WORKFLOW.md](docs/WORKFLOW.md).

## Project documents

[Spec](docs/SPEC.md) · [Plan](docs/PLAN.md) · [Data](docs/data.md) ·
[Evaluation plan](docs/eval-plan.md) · [Decisions](docs/decisions.md)

## Credits and licenses

ToolSense's own code is released under the [MIT License](LICENSE). It builds on:

| Work | Authors | License | Used for |
|---|---|---|---|
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | Microsoft | MIT | Base model |
| [glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | Glaive AI | Apache 2.0 | Training data |
| [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla) | Gorilla project, UC Berkeley | Apache 2.0 | Evaluation benchmark |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Qwen team, Alibaba Cloud | Apache 2.0 | Evaluation-only reference |

Tooling: Unsloth, Hugging Face transformers, PEFT, TRL and datasets, bitsandbytes,
llama.cpp and llama-cpp-python, FastAPI, Gradio, MLflow, Weights & Biases and Langfuse.

Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer.
No closed-model outputs are used as training data, labels or judges.

This is a non-commercial portfolio project.

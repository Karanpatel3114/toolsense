# ToolSense

**Fine-tuning a small open model to make reliable tool calls, cheaply and privately.**

AI agents depend on one skill: turning a request into the right tool call, such as
`get_order(order_id="A123")`, and knowing when *not* to call a tool at all. Large API
models do this well but cost money per call. ToolSense fine-tunes Microsoft's
**Phi-4-mini** (3.8B parameters, MIT license) with QLoRA so it calls tools reliably on
ordinary hardware, with a focus on reducing hallucinated function names and handling
refusals.

> **Status: v0.1 (core complete).** Fine-tuned model, evaluation against two baselines,
> a laptop-sized GGUF, an API and a demo. The live demo goes online once the free Hugging
> Face Space is available to this account (about 2026-12-28); until then it runs locally.
> Extras (DPO, quantization and decoding studies, monitoring) follow in [docs/PLAN.md](docs/PLAN.md).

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

Phi-4-mini fine-tuned with QLoRA (rank 16, 1,000 steps, about 1.5 hours on a free Kaggle T4)
on 16,723 Glaive examples. Every model gets the same prompt, greedy decoding and parser;
invalid output counts as wrong. Brackets are 95% bootstrap intervals.

**Our held-out split (dev, 777 examples, tools never seen in training):**

| | Phi-4-mini (base) | Qwen3-8B (2x larger) | **ToolSense (Phi-4-mini + QLoRA)** |
|---|---|---|---|
| Exact match (name and every argument) | 66.5% [63.3, 69.8] | 68.0% [64.5, 71.2] | **90.0% [87.8, 92.0]** |
| Correct calls (574 call examples) | 83.1% | 88.3% | **88.9%** |
| Correct `[]` when no tool fits or details are missing (203) | 19.7% | 10.3% | **93.1%** |
| Valid JSON | 89.7% | 100% | **99.9%** |
| Hallucinated function names | 0.0% | 0.0% | 0.0% |

**Berkeley Function Calling Leaderboard (BFCL), dev subset (300 questions, 60 per category):**

| | Base | Qwen3-8B | **ToolSense** |
|---|---|---|---|
| AST mean (simple, multiple, parallel, parallel multiple) | 52.9% | 91.7% | **70.4% [65.0, 75.4]** |
| Simple / multiple | 42% / 70% | 97% / 95% | **92% / 95%** |
| Parallel / parallel multiple | 48% / 52% | 85% / 90% | 42% / 53% |
| Irrelevance (answers `[]`) | 60% | 85% | 78% |

**What this shows**
- Fine-tuning fixes Phi-4-mini's main weaknesses, **output format and calling tools when
  details are missing**: +24 points of exact match on unseen tools, ahead of a model twice the
  size on this split.
- On BFCL, single calls jump from 42% to 92%. **Parallel calls don't improve**: Glaive has one
  call per turn, so the model never learned them. That's the main gap to Qwen3-8B.
- **Augmentation didn't help overall** (D-035): the augmented model tied on dev, gained 12
  points on BFCL irrelevance and lost 6 on BFCL calls, so the plain model ships.
- Phi-4-mini didn't hallucinate function names on our split, before or after fine-tuning
  (0.3% of calls on BFCL dev after).

**Laptop-sized model (M8):** the Q4_K_M GGUF (2.5 GB) matches the full adapter on dev: 90.5%
exact match, 0% hallucinated names, and **100% valid JSON with schema-constrained decoding**,
which costs no measurable time (about 10 s per request on a 4-core CPU and about 5 GB of
memory, measured on a Q4_K_M file of the same size in the M8 study).
Q4_K_M and Q8_0 are within noise of F16 ([quantization study](docs/notes/m8.md)).

**Engine caveat (honest reading):** under llama.cpp, base Phi-4-mini scores much higher on BFCL
dev (76–87% AST) than in the 4-bit transformers evaluation above, and ToolSense's BFCL lead over
the base model mostly disappears there (78–79%). The dev-split gain holds in both engines
(73% to 90.5% under llama.cpp). Correction: the v0.1 GGUF was the base model by mistake (D-037);
the numbers here come from the fixed export.

These are dev numbers. The test split is scored once, at the final evaluation (M12), so
nothing was tuned on it. Details: [baselines](docs/notes/m5.md), [fine-tuning](docs/notes/m6.md),
[decisions](docs/decisions.md), raw results in [eval/results](eval/results).

### Two bugs the evaluation caught
1. **Wrong labels (D-033).** Baseline errors showed models "missing refusals" 70% of the time.
   The data converter had labelled 7,826 conversations "no call" because the call came one
   assistant turn after "Sure, let me check". Fixed before any training.
2. **Garbled names that weren't in the weights (D-034).** About 30% of the first SFT answers had
   names like `search_ events`. A 15-minute diagnostic showed the adapter was fine: evaluating in
   the process that had just trained it caused the garbling. Generation now runs in a fresh process.

## Try it

```bash
uv sync --extra demo --extra serve
uv run python app/app.py                       # Gradio demo (fake model, no download)
uv run uvicorn app.api:app --port 8000          # API: POST /predict, GET /health
```

With the real model (install `llama-cpp-python`, which compiles llama.cpp, and download the
GGUF file):

```bash
uv pip install llama-cpp-python==0.3.38
TOOLSENSE_GGUF=models/toolsense-phi4mini-Q4_K_M.gguf uv run python app/app.py
docker build -f app/Dockerfile -t toolsense-api . && \
  docker run --rm -p 8000:8000 -v "$PWD/models:/models:ro" \
  -e TOOLSENSE_GGUF=/models/toolsense-phi4mini-Q4_K_M.gguf toolsense-api
```

The API refuses oversized requests, limits requests per minute, constrains decoding to a JSON
schema built from the request's own tools, and checks every answer. Calls are returned, never
executed.

### Monitoring and the CI gate (M11)
- **Drift monitor:** every answered request is reduced to numbers and flags (input length,
  tool count, refusal, invalid JSON, made-up name, latency), never its text. The demo's
  **Monitoring** tab and `GET /monitor` compare recent requests with the training data using
  the Population Stability Index (thresholds in `configs/monitor.yaml`).
- **Tracing (optional):** with Langfuse keys in `.env` and `uv sync --extra monitor`, the same
  record goes to Langfuse's free tier over its OpenTelemetry-based SDK.
- **CI gate:** on pull requests that change prompting, parsing, serving or configs, GitHub
  Actions runs the 50-request golden set through the pinned 4-bit model and the API's own
  code, and fails below 86% exact match, 100% valid JSON or any made-up tool name
  (`ci/thresholds.yaml`). It switches on when the model repo goes public at the v1.0 release. Details: [M11 notes](docs/notes/m11.md).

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

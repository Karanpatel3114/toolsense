# ToolSense: build spec (v1)

## Problem
AI agents (support bots, coding assistants, internal copilots) all depend on one skill: turning a request into the right tool call with the right arguments, and refusing when no tool fits. Large API models do this well but cost money per call, send data to a third party, and add latency. Small open models are cheap and private, but less reliable. Phi-4-mini's own model card notes it can sometimes hallucinate function names.

**The question ToolSense answers:** can QLoRA fine-tuning, targeted data augmentation and DPO make a 3.8B open model a reliable tool caller, measured on a standard benchmark, and served cheaply on a CPU?

## Who it's for
Teams building agents who want a small, private, low-cost tool-calling model, and need evidence of its accuracy, refusal behavior and serving cost.

## What it does
1. Input: a list of tools (JSON schemas) and a user message.
2. Output: a JSON array of tool calls (`[{"name": ..., "arguments": {...}}]`), or `[]` when no tool fits.
3. Every output is checked: valid JSON, the function exists, and the arguments match the schema.

## Training pipeline
1. **Data:** Glaive function-calling v2 (Apache 2.0), converted, filtered and split by tool name into train, dev and test.
2. **Augmentation (train only, code only):** schema perturbation, distractor tools, value swapping and refusal examples.
3. **SFT:** QLoRA (4-bit NF4) on Phi-4-mini with Unsloth on a Kaggle T4, trained twice (plain and augmented) for the ablation.
4. **Hyperparameter study:** LoRA rank 8, 16 and 32, tracked in Weights & Biases.
5. **DPO:** the SFT model's own wrong calls on train prompts are "rejected", the gold calls are "chosen", and DPO training pushes it away from its mistakes.

## Evaluation
- BFCL single-turn categories (simple, multiple, parallel, parallel multiple, irrelevance) plus our grouped test split.
- Compared systems: base Phi-4-mini, SFT plain, SFT augmented, + DPO, quantized GGUFs, and Qwen3-8B zero-shot as the larger reference.
- Studies: the augmentation ablation, constrained decoding, quantization (fp16, Q8_0, Q4_K_M) and LoRA rank.

## Architecture
```
 Mac: Claude Code · git · tests · data build + augmentation · scoring · local MLflow registry
   │ push                                     │ owner imports notebooks
   ▼                                          ▼
 GitHub (code, small results, CI gate)     Kaggle notebooks (free T4): preflight → smoke → SFT / DPO / eval / GGUF
   │                                          │ adapters, GGUF, datasets (private)        │ runs
   │                                          ▼                                          ▼
   │                                   Hugging Face Hub                          Weights & Biases
   ▼                                          │ pinned GGUF revision
 GitHub Actions: tests + golden-set gate      ▼
                                   Hugging Face ZeroGPU Space (free, Gradio):
                                   Gradio demo → toolsense.serve → llama.cpp (Q4_K_M, schema-constrained)
                                   (FastAPI + Docker image for local runs and the CI gate)
                                          │ masked traces (OpenTelemetry)
                                          ▼
                                   Langfuse (free Hobby) → PSI drift tab in Gradio
```

## Stack
| Layer | Choice |
|---|---|
| Language | Python 3.12 with uv |
| Base model | Phi-4-mini-instruct (3.8B, MIT) |
| Fine-tuning | Unsloth, TRL (SFTTrainer, DPOTrainer), PEFT (QLoRA, 4-bit NF4), bitsandbytes, fp16 on Kaggle T4 |
| Data | Hugging Face `datasets`, Glaive function-calling v2 (Apache 2.0), custom augmentation |
| Evaluation | BFCL (Apache 2.0) with its AST checker, custom metrics, bootstrap confidence intervals |
| Tracking | Weights & Biases (free), MLflow model registry (local) |
| Packaging | GGUF (Q8_0, Q4_K_M) through Unsloth or llama.cpp, Hugging Face Hub |
| Serving | FastAPI, llama-cpp-python with JSON-schema-constrained decoding |
| Demo | Gradio on a free Hugging Face ZeroGPU Space (Docker and Streamlit Spaces now need a paid plan, see D-018) |
| Monitoring | Langfuse (Hobby) through OpenTelemetry, a PSI drift monitor |
| Quality | pytest, Hypothesis, ruff, mypy, GitHub Actions with a golden-set evaluation gate |

## Order of work
**Core (M0-M7):** data, augmentation, evaluation harness, Kaggle foundation, baselines, SFT with the ablation, GGUF, demo, then the v0.1 release. **Extras (M8-M11):** constrained-decoding and quantization studies, the hyperparameter study and MLflow registry, DPO, Langfuse monitoring and the CI gate. **Release (M12):** final evaluation, cards and v1.0.

## Non-goals
- No multi-turn agents, no reinforcement learning with environments, no executing tool calls.
- No paid services, no closed-model outputs, no real user data.

## Risks and mitigations
| Risk | Mitigation |
|---|---|
| Kaggle notebook failures | Preflight cell, smoke mode first, pinned versions after M4, the notebook-checker subagent, the kaggle-debug skill, checkpoints and resume |
| Small gains on easy categories | Target the documented weakness (hallucinated names) and refusals, and report per-category results honestly |
| BFCL integration friction | Import BFCL's checker. If that's blocked, validate our checker against BFCL's examples and disclose it |
| Slow CPU demo | Q4_K_M, short outputs, constrained decoding, and measured latency stated honestly |
| Running out of time | Core first. v0.1 is resume-ready, and extras are optional additions |

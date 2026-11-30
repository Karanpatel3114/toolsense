---
license: mit
base_model: microsoft/Phi-4-mini-instruct
datasets:
  - glaiveai/glaive-function-calling-v2
language: [en]
pipeline_tag: text-generation
tags: [function-calling, tool-use, qlora, unsloth, gguf, llama.cpp]
---

# ToolSense: Phi-4-mini fine-tuned for reliable tool calling

ToolSense turns a request into the right tool call, for example
`get_order_status(order_id="A123")`, and answers `[]` when no tool fits or required details
are missing. It is Microsoft's Phi-4-mini-instruct (3.8B, MIT) fine-tuned with QLoRA on free
Kaggle T4 GPUs, evaluated on the Berkeley Function Calling Leaderboard (BFCL) and on a
held-out split of tools it never saw in training, and shipped as a 2.5 GB 4-bit GGUF that
runs on an ordinary CPU.

Code, notebooks, decision log and every raw result: <https://github.com/Karanpatel3114/toolsense>.

## How to use it

**Input:** a system message listing the tools as a JSON array, then the user message,
rendered with Phi-4-mini's own chat template. **Output:** a JSON array of calls,
`[{"name": "...", "arguments": {...}}]`, or `[]`.

```python
from llama_cpp import Llama  # pip install llama-cpp-python

llm = Llama("toolsense-phi4mini-Q4_K_M.gguf", n_ctx=4096, verbose=False)
tools = [
    {
        "name": "get_order_status",
        "description": "Look up an order",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    }
]
# The exact system prompt and the JSON-schema constraint are in toolsense.prompting and
# toolsense.serve (output_schema) in the repository; the API applies both for you.
```

This repo includes Phi-4-mini's `LICENSE` and Microsoft's `NOTICE.md`.

Constrained decoding (llama.cpp's JSON-schema grammar, built from the request's own tools)
guarantees a valid array of known tool names with schema-valid arguments. Calls are only
returned, never executed.

## Files

| Repo | What |
|---|---|
| `toolsense-phi4mini-gguf` | `toolsense-phi4mini-Q4_K_M.gguf` (2.49 GB, served) and `toolsense-phi4mini-Q8_0.gguf` (4.08 GB) |
| `toolsense-phi4mini-sft-plain` | The LoRA adapter (PEFT) for `microsoft/Phi-4-mini-instruct` |

## Training

- **Base model:** microsoft/Phi-4-mini-instruct, revision `cfbefacb99257ffa30c83adab238a50856ac3083`.
- **Data:** Glaive function-calling v2 (Apache 2.0), converted to single-turn examples,
  filtered, deduplicated and split by tool name, so dev and test contain only unseen tools
  (16,723 train examples). Dataset card: `toolsense-data`.
- **SFT:** QLoRA (4-bit NF4, LoRA r = 16, alpha = 32, all attention and MLP projections),
  1,000 steps (about one epoch) at an effective batch of 16, learning rate 2e-4 (linear,
  30 warmup steps), fp16 on one Kaggle T4, Unsloth. Loss on the assistant answer only.
- **Ablations:** four code-based augmentations (schema perturbation, distractor tools, value
  swapping, refusal examples) tied on dev and lost on BFCL calls, so the plain model ships
  (D-035). LoRA rank 8, 16 and 32 tie within noise (D-040). DPO on the model's own mistakes:
  it ties SFT on dev and test (92.7% vs 92.9% test exact match), trading a few correct calls for more correct refusals (96.0% vs 94.7% correct `[]`), so SFT ships (D-041).
- **Merge and export:** the adapter merged into the fp16 base with PEFT, converted with
  llama.cpp's converter (pinned commit) and quantized with llama.cpp b12373.

## Evaluation (95% bootstrap confidence intervals)

Every model is scored with the same prompt, greedy decoding, parser and metric code.
Invalid JSON, crashes and timeouts count as wrong.

**Held-out test split (tools never seen in training), scored once at the final evaluation:**

| 791 examples | Exact match | Correct calls (565) | Correct `[]` (226) | Valid JSON | Hallucinated names |
|---|---|---|---|---|---|
| Phi-4-mini (base) | 64.7% [61.1, 67.8] | 81.4% | 23.0% | 93.4% | 0.0% |
| Qwen3-8B (2x larger) | 65.7% [62.3, 68.9] | 88.0% | 10.2% | 99.7% | 0.0% |
| **ToolSense (SFT, shipped)** | **92.9% [91.0, 94.6]** | 92.2% | 94.7% | 100.0% | 0.0% |
| SFT + augmentation | 93.3% [91.5, 94.9] | 92.9% | 94.2% | 100.0% | 0.0% |
| SFT + DPO | 92.7% [90.8, 94.4] | 91.3% | 96.0% | 100.0% | 0.0% |

The three trained models tie within their intervals, as they did on dev.

**Dev split (777 examples), 4-bit NF4 transformers:**

| | Phi-4-mini (base) | Qwen3-8B (2x larger) | ToolSense |
|---|---|---|---|
| Exact match | 66.5% [63.3, 69.8] | 68.0% [64.5, 71.2] | **90.0% [87.8, 92.0]** |
| Correct `[]` when no tool fits (203) | 19.7% | 10.3% | **93.1%** |
| Valid JSON | 89.7% | 100% | 99.9% |
| Hallucinated function names | 0.0% | 0.0% | 0.0% |

**BFCL** (single-turn: simple, multiple, parallel, parallel multiple, irrelevance).

Full single-turn set (1,240 questions), 4-bit NF4 transformers, scored once at the final evaluation:

| | AST mean (1,000) | Simple (400) | Multiple (200) | Parallel (200) | Parallel multiple (200) | Irrelevance (240) |
|---|---|---|---|---|---|---|
| Phi-4-mini (base) | 52.2% [49.1, 55.6] | 42.8% | 63.0% | 48.5% | 54.5% | 62.9% |
| Qwen3-8B (2x larger) | 92.8% [91.1, 94.4] | 96.0% | 93.0% | 92.0% | 90.0% | 85.4% |
| **ToolSense (SFT, shipped)** | **69.5% [66.7, 72.2]** | 91.0% | 94.0% | 44.0% | 49.0% | 75.8% |

Valid JSON rises from 85.8% to 99.4%. Without constrained decoding, 0.2% of ToolSense's calls
on BFCL used a name not in the tool list (3 of 1,446; base model 0.1%); the served GGUF's
constrained decoding rules this out.

## Quantization and serving (dev, llama.cpp b12373)

| ToolSense GGUF | Size | Dev exact match | Valid JSON (constrained) | CPU latency, 4 threads | Memory |
|---|---|---|---|---|---|
| Q4_K_M (served) | 2.49 GB | 90.5% [88.3, 92.4] | 100% | about 9.5 s per request* | about 5.1 GB RAM** |

\* Mean over the export's 30-request CPU sanity check. \*\* Measured on a GGUF of the same
architecture and size (the base model's Q4_K_M, M8 study), where Q4_K_M and Q8_0 are within
noise of F16 on every metric and constrained decoding costs no measurable CPU time (10.6 s vs
10.7 s per request, 4 threads).

**Engine caveat:** under llama.cpp, base Phi-4-mini scores much higher on BFCL dev (76-87% AST)
than under 4-bit NF4 transformers (52.9%), and ToolSense's BFCL lead over the base model
mostly disappears there (78-79%). The gain on the dev split holds in both engines
(73% to 90.5% under llama.cpp).

## Intended use and limitations

- Single-turn tool selection and argument filling for agent prototypes and research. It
  doesn't execute tools; review its calls before connecting it to anything with real-world
  effects.
- **Parallel calls are weak:** Glaive has one call per turn, so the model never learned to
  emit several calls at once; that is the main gap to Qwen3-8B on BFCL.
- English only; evaluated on single-turn requests with up to a few tools. Large tool lists,
  multi-turn agents and other languages are not evaluated.
- The training data is synthetic (Glaive); real user phrasing may differ.
- Demo model, not for production use. Non-commercial portfolio project.

## Credits and licenses

Phi-4-mini-instruct (Microsoft, MIT): the base model; this model keeps the MIT license and
notice. Glaive function-calling v2 (Glaive AI, Apache 2.0): training data. BFCL (Gorilla
project, UC Berkeley, Apache 2.0): evaluation. Qwen3-8B (Alibaba Cloud, Apache 2.0):
evaluation-only reference. Built with Unsloth, TRL, PEFT, transformers, bitsandbytes and
llama.cpp. Not affiliated with any of them.

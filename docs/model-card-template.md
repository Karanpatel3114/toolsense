---
license: mit
base_model: microsoft/Phi-4-mini-instruct
datasets:
  - glaiveai/glaive-function-calling-v2
tags: [function-calling, tool-use, qlora, dpo, unsloth, gguf]
---

# ToolSense: Phi-4-mini fine-tuned for reliable tool calling

## What it does
Given a list of tools (JSON schemas) and a user message, it returns a JSON array of tool calls, or `[]` when no tool fits.

## Training
- **Base model:** microsoft/Phi-4-mini-instruct (3.8B, MIT), revision <rev>.
- **Data:** Glaive function-calling v2 (Apache 2.0), filtered and split by tool set. Augmentations: schema perturbation, distractor tools, value swapping, refusal examples.
- **SFT:** QLoRA (4-bit NF4, LoRA r=<r>, alpha <a>), <steps> steps, learning rate <lr>, Unsloth on a Kaggle T4.
- **DPO:** <pairs> pairs from the SFT model's own mistakes on train prompts, beta <b>.

## Evaluation (95% confidence intervals)
| System | BFCL overall | Irrelevance | Exact match (test) | Hallucinated names | Valid JSON |
|---|---|---|---|---|---|
| <fill from eval/results only> | | | | | |

## Quantization (dev subset of 300, CPU)
| Format | Accuracy | Latency | Memory |
|---|---|---|---|
| <fill> | | | |

## Intended use and limitations
- Single-turn tool selection and argument filling for agent prototypes. It doesn't execute tools.
- Evaluated on English, BFCL single-turn categories and a test split grouped by tool set. Behavior on very large tool lists or multi-turn agents isn't evaluated.
- Use human review before connecting it to tools with real-world effects.

## Credits and licenses
Phi-4-mini-instruct (Microsoft, MIT). Glaive function-calling v2 (Glaive AI, Apache 2.0). BFCL (Gorilla project, UC Berkeley, Apache 2.0). Not affiliated with any of them.

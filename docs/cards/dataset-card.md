---
license: apache-2.0
source_datasets:
  - glaiveai/glaive-function-calling-v2
task_categories:
  - text-generation
tags:
  - function-calling
  - tool-use
---

# ToolSense processed data

Single-turn tool-calling examples for training and evaluating ToolSense, a QLoRA
fine-tune of Phi-4-mini. Each example has a list of tools (JSON schemas), one user
message, and the target: a list of calls, or `[]` when no tool should be called.

## Source
Derived from [Glaive function-calling v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)
by Glaive AI (Apache 2.0), revision `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`.

**Provenance.** The source card does not describe how the data was generated. Glaive
stated publicly (dataset discussion #7, 2024-07-08) that it used "an in-house data
generation pipeline which uses finetuned models (using open source models as the base)"
and "no hosted model API". This dataset relies on that statement.

## Format
```json
{"id": "glaive-000123", "tools": [{"name": "...", "description": "...", "parameters": {...}}],
 "messages": [{"role": "user", "content": "..."}], "target_calls": [{"name": "...", "arguments": {...}}]}
```

## Processing
1. Each conversation becomes one example: its first user message, and the assistant's next
   action. The assistant's consecutive turns are read together, so a call that follows a
   "Sure, let me check" turn is the target (D-033); a text-only reply such as a refusal or a
   clarifying question becomes `[]`.
2. Filtered (counts per reason):

| Step | Examples |
|---|---|
| raw records | 112960 |
| dropped: unparseable_tools | 93 |
| dropped: unparseable_call | 4 |
| dropped: no_tools | 34598 |
| dropped: duplicate_tool_names | 350 |
| dropped: non_finite_number | 1 |
| dropped: invalid_tool_schema | 30 |
| dropped: schema_violation | 409 |
| dropped: duplicate | 27481 |
| kept | 49994 |

3. Split by **tool name**: each function name belongs to exactly one split, so dev and test
   contain only tools never seen in training. Repeated prompts are limited: train keeps at
   most 5 copies of a prompt, and dev and test keep one copy of prompts
   never seen in train. Split seed: 20261128.

| Split | Examples | With a call | With `[]` | Tool names |
|---|---|---|---|---|
| train | 16723 | 12856 | 3867 | 371 |
| dev | 777 | 574 | 203 | 313 |
| test | 791 | 565 | 226 | 302 |

## Augmentation (train only)
Two training sets of the same size as the train split, for the augmentation ablation: `train_plain.jsonl` (the train split) and `train_augmented.jsonl` (half original examples, half augmented). Seed: 20261129. Augmentations: schema perturbation (renamed functions and parameters, shuffled tools, reworded descriptions), distractor tools (look-alike train tools), value swapping (numbers, dates, places and names changed in both the message and the call), and refusals (train requests paired with unrelated train tools, target `[]`).

| Augmentation | Generated | Used in the augmented set |
|---|---|---|
| schema | 16723 | 3346 |
| distractor | 12726 | 2090 |
| values | 6334 | 1254 |
| refusal | 12856 | 1672 |
| original | 16723 | 8361 |

| Set | Examples | With a call | With `[]` |
|---|---|---|---|
| plain | 16723 | 12856 | 3867 |
| augmented | 16723 | 12297 | 4426 |

## DPO pairs (`dpo_pairs.jsonl`)
256 preference pairs for DPO (M10): the shipped SFT adapter answered 6,000 seeded `train_plain`
prompts and was exactly right on 5,744; each wrong answer is a pair with the gold answer as
`chosen` and the model's own answer as `rejected` (170 wrong arguments, 72 missed refusals,
14 false refusals; `dpo_report.md`). Train prompts only; dev and test were never used.

## Evaluation discipline
`dev.jsonl` is for all tuning. `test.jsonl` was scored only at the baseline and once at the
final evaluation, never for choosing models or settings.

## Intended use and limitations
For research and portfolio use in training and evaluating tool-calling models (a
non-commercial portfolio project). The data is synthetic and inherits the source's style and any errors that
filtering didn't catch. `[]` covers both "no tool fits" and "details are missing". Glaive
has at most one call per turn, so parallel calls are not represented.

## Credits
Glaive AI for the source data (Apache 2.0). Processing code: the ToolSense repository (MIT).

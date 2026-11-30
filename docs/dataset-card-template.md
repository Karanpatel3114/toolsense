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
by Glaive AI (Apache 2.0), revision `{revision}`.

**Provenance.** The source card does not describe how the data was generated. Glaive
stated publicly (dataset discussion #7, 2024-07-08) that it used "an in-house data
generation pipeline which uses finetuned models (using open source models as the base)"
and "no hosted model API". This dataset relies on that statement.

## Format
```json
{{"id": "glaive-000123", "tools": [{{"name": "...", "description": "...", "parameters": {{...}}}}],
 "messages": [{{"role": "user", "content": "..."}}], "target_calls": [{{"name": "...", "arguments": {{...}}}}]}}
```

## Processing
1. Each conversation becomes one example: its first user message, and the assistant's next
   action. The assistant's consecutive turns are read together, so a call that follows a
   "Sure, let me check" turn is the target (D-033); a text-only reply such as a refusal or a
   clarifying question becomes `[]`.
2. Filtered (counts per reason):

{filter_table}

3. Split by **tool name**: each function name belongs to exactly one split, so dev and test
   contain only tools never seen in training. Repeated prompts are limited: train keeps at
   most {train_max_per_prompt} copies of a prompt, and dev and test keep one copy of prompts
   never seen in train. Split seed: {seed}.

{split_table}

## Augmentation (train only)
{augmentation}

## Intended use and limitations
For research and portfolio use in training and evaluating tool-calling models (a
non-commercial portfolio project). The data is synthetic and inherits the source's style and any errors that
filtering didn't catch. `[]` covers both "no tool fits" and "details are missing". Glaive
has at most one call per turn, so parallel calls are not represented.

## Credits
Glaive AI for the source data (Apache 2.0). Processing code: the ToolSense repository (MIT).

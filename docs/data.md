# Data, splits, augmentation and licenses

## Sources
| Item | Source and pinned revision | License (checked 2026-11-28) | Use |
|---|---|---|---|
| Training data | `glaiveai/glaive-function-calling-v2` @ `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac` | Apache 2.0 | Train, dev, test (after grouped splitting) |
| Benchmark | BFCL (Gorilla project, UC Berkeley): `bfcl-eval==2026.3.23` on PyPI, HF dataset `gorilla-llm/Berkeley-Function-Calling-Leaderboard` @ `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda` | Apache 2.0 | Evaluation only |
| Base model | `microsoft/Phi-4-mini-instruct` @ `cfbefacb99257ffa30c83adab238a50856ac3083` | MIT; keep Microsoft's copyright notice and NOTICE.md | Fine-tuning base |
| Reference model | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218` | Apache 2.0 | Evaluation only (4-bit) |

Licenses were confirmed on each official page (Hugging Face cards, LICENSE files and API, the Gorilla repo LICENSE, PyPI) on 2026-11-28; see D-016. Credit all four in the README, the model card and the demo.

**Provenance of the training data (D-017).** The Glaive v2 card is empty about how the data was made. In a public discussion on the dataset (discussion #7, 2024-07-08), Glaive stated: "We have built an in-house data generation pipeline which uses finetuned models (using open source models as the base) to generate all data. We don't use any hosted model API to build the datasets." We rely on that statement and the Apache 2.0 license, and disclose it in the dataset card and README.

## Unified format
```json
{
  "id": "glaive-000123",
  "tools": [{"name": "get_order", "description": "...", "parameters": {"type": "object", "properties": {...}, "required": [...]}}],
  "messages": [{"role": "user", "content": "Where is my order A123?"}],
  "target_calls": [{"name": "get_order", "arguments": {"order_id": "A123"}}]
}
```
`target_calls` is `[]` when the correct behavior is to call no tool.

## Filtering (M1.3)
Drop examples with:
- unparseable function definitions or calls
- calls to functions not in the tool list
- arguments that violate the schema
- exact duplicates
- length over the configured token limit

- conversations with no tools (plain chat, nothing to learn about tool calling)
- tool lists with duplicate names or invalid JSON schemas

`filter_report.md` (saved with the processed data) records the counts per reason. Result of the build after the label fix (D-033, 2026-11-28): 112,960 raw records, **49,994 kept** (29,408 with a call, 20,586 with `[]`). Dropped: 34,598 with no tools, 27,481 exact duplicates (many conversations open with the same first message), 409 schema violations, 4 unparseable calls, 350 duplicate tool names, 93 unparseable tool definitions, 30 invalid tool schemas, 1 with a non-finite number (Infinity, which strict JSON cannot store), 0 over 1,024 tokens (the longest kept example is 551 tokens).

## Grouped splits (M1.4, D-020)
- Each **tool name** belongs to exactly one split. Names are normalized across naming styles (`calculate_tip`, `calculateTip` and `calculatetip` are one tool; simple plurals are folded; D-026). Grouping by whole tool sets would still leak: {A} and {A, B} are different sets that share tool A.
- Tool names are shuffled with a fixed seed, and dev and test are filled to at most 5% of examples each. Tools used by more than 100 examples always go to train, so dev and test hold many distinct tools.
- An example goes to the split that owns all its tools. Examples whose tools span two splits are dropped and counted.
- The seed, the tool-to-split assignment (`split_assignment.json`) and `split_report.md` are saved with the data.
- Result: **no function name appears in more than one split**, tested in `tests/test_data_split.py`.

- **Repeated prompts are limited (D-021).** Glaive repeats generic requests thousands of times ("Can you please book a flight for me from New York to London?" appears 1,987 times in train). Train keeps at most 5 copies of a prompt, each with different tools. Dev and test keep one example per prompt and drop any prompt that also appears in train (and dev drops prompts that are in test), so held-out scores measure unseen requests as well as unseen tools.

Build after the label fix (D-033, 2026-11-28, seed 20261128):

| Split | Examples | With a call | With `[]` | Tool names |
|---|---|---|---|---|
| train | 16,723 | 12,856 | 3,867 | 371 |
| dev | 777 | 574 | 203 | 313 |
| test | 791 | 565 | 226 | 302 |

Dropped: 1,677 examples whose tools span two splits, then repeated prompts (train 28,322, dev 846, test 858; dev also drops any prompt that is in test). With about 780 held-out examples, 95% confidence intervals are about plus or minus 3.5 points; BFCL is the second, independent benchmark.

## Augmentation (M2, train split only)
| Augmentation | Purpose | Invariant checked |
|---|---|---|
| Schema perturbation | Stop the model memorizing names (reduces hallucinated names) | Renamed calls still match the renamed tools |
| Distractor tools | Pick the right tool among look-alikes | The target is still the original tool, and distractors are never targets |
| Value swapping | Copy values from the request, not from training memory | Every swapped value appears in both the message and the call |
| Refusal examples | Say no when nothing fits | No tool in the list can satisfy the request, and the target is `[]` |

**The ablation:** plain and augmented training sets have the **same number of examples**. The augmented set mixes in augmented examples at the configured ratio.

Build after the label fix (D-033, 2026-11-28, seed 20261129, `uv run python -m toolsense.augment`): both sets have 16,723 examples. The augmented set is half original train examples (8,361) and half augmented: schema 3,346, distractor 2,090, values 1,254, refusal 1,672, sampled from 16,723 / 12,726 / 6,334 / 12,856 generated (none over the token limit). Calls vs `[]`: plain 12,856 / 3,867, augmented 12,297 / 4,426. No augmented tool name matches a dev or test tool. Details in D-022 to D-024 and D-027.

## Golden set (M3.7)
50 fixed dev examples (seeded, `uv run python -m toolsense.golden`), stored in `ci/golden.jsonl` for the CI evaluation gate: 30 single calls, 5 calls whose tool list also holds another tool (all such examples in dev), and 15 refusals. Glaive has no multi-call examples, and dev is never augmented, so the golden set has no multi-call or synthetic distractor examples.

## DPO pairs (M10)
- **Prompts:** train split only.
- **Rejected:** the SFT model's wrong outputs (hallucinated name, wrong tool, wrong arguments, a missed refusal or a wrong refusal).
- **Chosen:** the gold calls.
- Prompts the SFT model already gets right are skipped. `dpo_report.md` records counts per error type.

## Storage
Processed and augmented data lives in a **private** Hugging Face dataset repo, loaded by revision in notebooks, with a dataset card (`docs/dataset-card-template.md`). Nothing large goes in git.

Published 2026-11-28 with `uv run python -m toolsense.data.publish` to the owner's private dataset `toolsense-data`, revision `d80dd40dc1208cdf92f2988d868cce1fc6f11ab3` (republished after the D-033 label fix; the first upload was `c0871f1d`): the train, dev and test splits, both ablation training sets, the filter, split and augmentation reports, the tool-to-split assignment and the dataset card. The publish command checks that the repo is private before uploading.

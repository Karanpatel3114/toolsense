---
name: augment-data
description: Build, extend or debug ToolSense's training data, including Glaive v2 conversion, filtering, grouped splits and the four code-based augmentations (schema perturbation, distractor tools, value swapping, refusal examples), with invariant checks and an augmentation report. Use this for any work in src/toolsense/data or src/toolsense/augment, whenever the owner mentions data, augmentation, splits or refusals, or when evaluation shows a failure type more data could fix.
---

# Augment data

The rules are in `.claude/rules/data-and-augmentation.md`.

## Pipeline (all on the Mac, deterministic, seeded)
1. **Build:** `uv run python -m toolsense.data.build --config configs/data.yaml` loads Glaive v2 at a pinned revision, converts it to the unified format, filters it, and writes grouped train, dev and test splits plus `data_report.md`.
2. **Augment:** `uv run python -m toolsense.augment --config configs/augment.yaml` applies the enabled augmentations to **train only**, and writes `augment_report.md` with counts per type, the seed and the config.
3. **Check:** the property tests confirm every augmented example passes the invariants (valid tool names, schema-valid arguments, refusals truly unanswerable).
4. **Publish:** push the processed splits to a private Hugging Face dataset repo with a dataset card (from `docs/dataset-card-template.md`) so Kaggle notebooks can load them by revision.

## Augmentations
| Name | What it does | Config key |
|---|---|---|
| Schema perturbation | Renames functions and parameters consistently, shuffles tool order, applies template-based description rewrites | `schema_perturbation` |
| Distractor tools | Adds look-alike tools that aren't the answer | `distractors` |
| Value swapping | Swaps names, dates, numbers and places consistently in the message and the call | `value_swap` |
| Refusal examples | Builds requests no tool can satisfy, with target `[]` | `refusals` |

## For the augmentation ablation
- Build two training sets of the **same size**: plain (no augmentation) and augmented. Mix augmented examples in at the ratio in config, so the comparison is fair.
- Never use dev or test examples as augmentation seeds.

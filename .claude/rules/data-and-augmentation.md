---
paths:
  - "src/toolsense/data/**"
  - "src/toolsense/augment/**"
  - "configs/data.yaml"
  - "configs/augment.yaml"
---
# Data and augmentation rules

- **Source:** Glaive function-calling v2 (`glaiveai/glaive-function-calling-v2`, Apache 2.0) at a pinned revision. Credit it everywhere it's used.
- **Unified format:** every example becomes `{tools: [...], messages: [...], target_calls: [...]}`, where `target_calls` is `[]` when the correct behavior is to call no tool. Converting the source format lives in one tested module.
- **Filtering:** drop examples with unparseable function definitions or calls, calls to functions not in the tool list, arguments that violate the schema, duplicates, and examples over the length limit in config. The filter report (counts per reason) is saved with the data.
- **Grouped splits:** split train, dev and test **by tool name** (D-020): each normalized tool name belongs to exactly one split, and examples whose tools span two splits are dropped. No tool appears in more than one split. The split seed and the tool-to-split assignment are saved. This prevents the model from passing the test by memorizing tools.
- **Augmentation applies to the train split only.** Never augment dev or test.
- **Augmentations** (all deterministic, seeded, code only, controlled by `configs/augment.yaml`):
  1. **Schema perturbation:** rename functions and parameters consistently, shuffle tool order, and lightly rewrite descriptions from templates.
  2. **Distractor tools:** add look-alike tools (similar names or descriptions) that are not the correct answer.
  3. **Value swapping:** replace names, dates, numbers and places consistently in both the user message and the target call.
  4. **Refusal examples:** pair requests with tool lists where nothing fits, with target `[]`.
- **Invariants checked by tests on every augmented example:** every target call names a tool in that example's tool list, its arguments satisfy that tool's schema, and refusal examples have no tool able to satisfy the request.
- **Optional paraphrasing (extras only):** rewording user requests with an open, Apache-licensed model on Kaggle. Never a closed API.
- The augmentation report records counts per augmentation type, the seed and the config.

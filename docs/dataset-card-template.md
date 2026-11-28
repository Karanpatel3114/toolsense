---
license: apache-2.0
source_datasets:
  - glaiveai/glaive-function-calling-v2
---

# ToolSense processed data

## Source
Derived from Glaive function-calling v2 (Glaive AI, Apache 2.0), revision <rev>.

## Processing
- Converted to a unified format: tools, messages and target calls (`[]` for refusals).
- Filtered: <counts per reason from data_report.md>.
- Split by tool-set hash: train <n>, dev <n>, test <n>. No tool schema appears in two splits.

## Augmentation (train only)
<counts per type from augment_report.md>, seed <seed>.

## Intended use and limitations
For research and portfolio use in training and evaluating tool-calling models. It inherits the source's synthetic nature and any errors not caught by filtering.

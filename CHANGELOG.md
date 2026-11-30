# Changelog

All notable changes to ToolSense. Decisions are numbered as in [docs/decisions.md](docs/decisions.md).

## v1.0.0 (2026-11-30)

The final evaluation and the extras: every headline number now comes from the held-out test
split and the full BFCL single-turn set, scored once.

### Added
- **Final evaluation (M12.1):** the test split (tools never seen in training) for the three
  trained models and the full BFCL single-turn set for the shipped model, from pinned Hub
  revisions in a session that never trained. ToolSense scores 92.9% [91.0, 94.6] exact match
  on unseen tools (base Phi-4-mini 64.7%, Qwen3-8B 65.7%) and 69.5% BFCL AST (base 52.2%).
- **Constrained-decoding and quantization study (M8):** Q4_K_M, Q8_0 and F16 GGUFs on dev and
  the BFCL dev subset, free and schema-constrained, plus CPU latency and memory.
- **LoRA rank study and MLflow registry (M9):** rank 8, 16 and 32 on a fixed subset; a local
  registry of every version with its Hub revision, scores and a `production` alias.
- **DPO on the model's own mistakes (M10):** collection on 6,000 train prompts, 256 pairs,
  DPO with TRL against the SFT adapter as the frozen reference.
- **Monitoring and the CI gate (M11):** a PSI drift monitor against training statistics (the
  demo's Monitoring tab and `GET /monitor`), optional Langfuse tracing of lengths, counts and
  flags only, and a GitHub Actions gate that runs 50 golden requests through the real 4-bit
  model.
- Model card and dataset card; the GGUF, the shipped adapter and the processed dataset are
  public on the Hugging Face Hub.

### Fixed
- **The GGUF export shipped the base model's weights (D-037).** A file-copy step overwrote
  the merged weights with the base shards; v0.1's GGUF was base Phi-4-mini. Re-exported:
  Q4_K_M matches the full adapter on dev (90.5% exact match).
- **Evaluation from a training session garbled names (D-038).** Scoring launched from a
  kernel that had trained with Unsloth corrupted about 30% of function names, even in a
  child process. Every adapter is now scored from its pinned Hub revision in a kernel that
  never trained; the affected rank-study scores were discarded and re-measured.

### Findings
- Rank 8, 16 and 32 tie (90.6-91.0% dev), and a 400-step run on 38% of the data matches the
  full run (D-040).
- DPO ties SFT exactly on dev and BFCL dev, trading a few correct calls for more correct
  refusals, so SFT stays in production (D-041).
- Under llama.cpp the base model scores much higher on BFCL than under 4-bit transformers,
  so the BFCL lead is engine-dependent; the gain on unseen tools holds in both engines.

## v0.1.0 (2026-11-29)

The core: data pipeline with tool-name-grouped splits and four code-only augmentations, the
evaluation harness (BFCL checker port, bootstrap intervals), Kaggle notebooks with preflight,
smoke mode and Hub checkpoints, QLoRA SFT with the augmentation ablation, GGUF export, the
FastAPI service with schema-constrained decoding, and the Gradio demo.

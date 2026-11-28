---
name: run-eval
description: Evaluate ToolSense models (base Phi-4-mini, SFT plain, SFT augmented, DPO, quantized GGUFs, and the Qwen3-8B reference) on BFCL single-turn categories and our grouped test or dev split, with exact-match, hallucinated-name, valid-JSON and refusal metrics plus confidence intervals. Results are saved with date and commit and compared with the previous run. Use this after any training run, before updating README numbers, for the constrained-decoding and quantization studies, and whenever the owner asks how good the model is.
---

# Run evaluation

The rules are in `.claude/rules/evaluation.md`. The plan is in docs/eval-plan.md.

## Steps
1. Make sure the working tree is committed, so results map to one commit hash.
2. Choose the split:
   - `dev` plus the fixed BFCL dev subset by default
   - `test` plus the full BFCL single-turn set only at the M5 baseline or when the owner says "final run" (M12)
3. Generation runs in a Kaggle notebook (`kaggle-notebook` skill), with greedy decoding, the same prompt format and max new tokens for every model, and outputs saved as `predictions.jsonl`. The constrained-decoding study runs each model with and without schema constraints on the same subset.
4. Download the predictions and score them on the Mac: `uv run python -m toolsense.evaluate --run eval/results/tmp/<run>`. This writes a new `eval/results/<YYYY-MM-DD>-<shorthash>-<model>-<split>/` (never overwritten) with `metrics.json`, `metrics.md`, predictions and the exact configs.
5. Log the metrics to the model's MLflow registry entry (from M9 on) and link the W&B run.
6. Ask the `experiment-auditor` subagent to review the run.
7. Summarize for the owner in plain language: the headline numbers with confidence intervals, the change from the previous system, the biggest error types (wrong tool, wrong argument, hallucinated name, missed refusal, invalid JSON), and whether differences are real or within noise.
8. Commit the small result files with `commit-step`. Update the README only from these files, citing date and commit.

## Never
- Tune anything on the test split or the full BFCL set.
- Drop failed generations from the denominator.
- Compare models evaluated with different prompts, inputs or decoding settings.

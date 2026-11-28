# Evaluation rules

- **Benchmark:** the Berkeley Function Calling Leaderboard (BFCL, Apache 2.0), single-turn categories: simple, multiple, parallel, parallel multiple, and irrelevance. Pin the BFCL version or commit. Use BFCL's own AST checker where it can be imported. If it can't, use our checker, validated against BFCL's published examples, and say so in the README.
- **Our own test set:** the grouped test split from docs/data.md.
- **Same conditions for every model:** the same prompt format (`toolsense.prompting`), the same inputs, greedy decoding, the same max new tokens, and the same parser and metric code.
- **Metrics:**
  - BFCL accuracy per category and overall
  - exact match (function name and every argument) on our test split
  - hallucinated-function-name rate (calls to a name not in the tool list)
  - valid-JSON rate
  - refusal accuracy
  - latency, with the hardware named
- **Failures count:** invalid JSON, crashes and timeouts are wrong answers, never skipped.
- **Uncertainty:** 95% bootstrap confidence intervals over examples for every headline number, with the example counts shown.
- **Test-split discipline:** the test split and the full BFCL set are run at the M5 baseline and in the final evaluation (M12) only. All tuning (hyperparameters, augmentation choices, DPO settings, prompt format) uses dev and a fixed BFCL dev subset.
- **Comparisons:** base Phi-4-mini (zero-shot), ToolSense SFT without augmentation, ToolSense SFT with augmentation, ToolSense + DPO, and Qwen3-8B zero-shot (4-bit, evaluation only) as the larger reference.
- **Results files:** every run writes a new `eval/results/<date>-<shorthash>-<model>-<split>/` (never overwritten) with `metrics.json`, `metrics.md`, predictions and the exact configs and model revisions.
- **Honest write-up:** report every system next to the others, including where fine-tuning didn't help, and state the limitations.

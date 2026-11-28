# Evaluation plan

## Questions
1. How much does QLoRA SFT improve Phi-4-mini's tool calling on BFCL and our test split?
2. Does augmentation reduce hallucinated function names and improve refusals, at the same training budget?
3. Does DPO on the model's own mistakes help beyond SFT?
4. How close does the 3.8B fine-tuned model get to Qwen3-8B zero-shot?
5. How much do constrained decoding and quantization change validity, accuracy, speed and memory?

These are questions, not promised results. The README reports whatever the data shows.

## Systems
- base Phi-4-mini (zero-shot)
- SFT plain
- SFT augmented
- SFT augmented + DPO
- Qwen3-8B (zero-shot, 4-bit, reference)
- the production model as Q8_0 and Q4_K_M GGUF

## Data
- **BFCL single-turn categories:** simple, multiple, parallel, parallel multiple, irrelevance. A fixed **dev subset** (seeded) is used for all tuning, and the full set only at M5 and M12.
- **Our grouped dev and test splits.**

## Metrics
| Metric | Meaning |
|---|---|
| BFCL accuracy | Per category, `bfcl_ast_mean` (mean of the four AST categories, like BFCL's AST summary) and `bfcl_overall` (all five, irrelevance included), scored by the validated port of BFCL's AST checker (D-029); prompts use our format, so not directly leaderboard-comparable (D-028) |
| Exact match | Function name and every argument correct (our test split) |
| Hallucinated-name rate | Share of predicted calls naming a function not in the tool list (n = number of predicted calls; always read next to the valid-JSON rate, because invalid outputs make no calls) |
| Valid-JSON rate | Share of outputs that parse into the expected structure |
| Refusal accuracy | Correct `[]` when nothing fits, without refusing when a tool fits |
| Latency and memory | Per request, with the hardware named (Kaggle T4 GPU or CPU, the Space CPU) |

## Protocol
- The same prompt format, inputs, greedy decoding and max new tokens for every system.
- Failures count as wrong.
- 95% bootstrap confidence intervals over examples, with example counts.
- The augmentation ablation and DPO comparison change **one thing at a time**, with the same steps and seed.
- **Quantization study:** fp16 is measured with transformers on the T4. Q8_0 and Q4_K_M are measured with llama.cpp on CPU, on the same 300-example dev subset. The engine difference is stated in the README.
- **Constrained-decoding study:** the same GGUF with and without llama.cpp's JSON-schema constraint, on the same subset.
- The `experiment-auditor` reviews every results folder before numbers reach the README.

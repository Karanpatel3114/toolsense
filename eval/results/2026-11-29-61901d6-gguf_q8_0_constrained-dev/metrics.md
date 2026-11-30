# gguf_q8_0_constrained on dev

- Date: 2026-11-29; commit: `61901d6`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.740 | 0.707 to 0.768 | 777 |
| exact_match_calls | 0.901 | 0.876 to 0.924 | 574 |
| refusal_accuracy | 0.286 | 0.227 to 0.346 | 203 |
| false_refusal_rate | 0.000 | 0.000 to 0.000 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 719 |

| Outcome | Examples |
|---|---|
| correct | 575 |
| missed_refusal | 145 |
| wrong_arguments | 57 |

Latency per request: mean 1.68 s, p50 1.65 s, p90 2.49 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

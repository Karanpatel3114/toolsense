# gguf_f16_constrained on dev

- Date: 2026-11-29; commit: `61901d6`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.741 | 0.710 to 0.770 | 777 |
| exact_match_calls | 0.899 | 0.874 to 0.923 | 574 |
| refusal_accuracy | 0.296 | 0.237 to 0.360 | 203 |
| false_refusal_rate | 0.000 | 0.000 to 0.000 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 717 |

| Outcome | Examples |
|---|---|
| correct | 576 |
| missed_refusal | 143 |
| wrong_arguments | 58 |

Latency per request: mean 2.22 s, p50 2.14 s, p90 3.30 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

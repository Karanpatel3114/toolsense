# gguf_f16_free on dev

- Date: 2026-11-29; commit: `61901d6`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.718 | 0.685 to 0.748 | 777 |
| exact_match_calls | 0.892 | 0.868 to 0.916 | 574 |
| refusal_accuracy | 0.227 | 0.171 to 0.284 | 203 |
| false_refusal_rate | 0.010 | 0.003 to 0.020 | 574 |
| valid_json | 0.958 | 0.943 to 0.973 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 692 |

| Outcome | Examples |
|---|---|
| correct | 558 |
| false_refusal | 6 |
| invalid_output | 33 |
| missed_refusal | 130 |
| wrong_arguments | 50 |

Latency per request: mean 2.36 s, p50 2.19 s, p90 3.41 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

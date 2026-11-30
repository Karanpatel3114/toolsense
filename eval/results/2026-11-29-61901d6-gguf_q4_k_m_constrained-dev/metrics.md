# gguf_q4_k_m_constrained on dev

- Date: 2026-11-29; commit: `61901d6`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.730 | 0.699 to 0.759 | 777 |
| exact_match_calls | 0.887 | 0.860 to 0.911 | 574 |
| refusal_accuracy | 0.286 | 0.223 to 0.345 | 203 |
| false_refusal_rate | 0.012 | 0.005 to 0.022 | 574 |
| valid_json | 0.999 | 0.996 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 711 |

| Outcome | Examples |
|---|---|
| correct | 567 |
| false_refusal | 7 |
| invalid_output | 1 |
| missed_refusal | 144 |
| wrong_arguments | 58 |

Latency per request: mean 1.58 s, p50 1.50 s, p90 2.37 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

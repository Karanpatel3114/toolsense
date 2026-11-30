# gguf_q4_k_m_free on dev

- Date: 2026-11-30; commit: `904a799`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.905 | 0.882 to 0.925 | 777 |
| exact_match_calls | 0.901 | 0.875 to 0.923 | 574 |
| refusal_accuracy | 0.916 | 0.877 to 0.951 | 203 |
| false_refusal_rate | 0.009 | 0.002 to 0.017 | 574 |
| valid_json | 0.999 | 0.996 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 585 |

| Outcome | Examples |
|---|---|
| correct | 703 |
| false_refusal | 5 |
| invalid_output | 1 |
| missed_refusal | 17 |
| wrong_arguments | 51 |

Latency per request: mean 1.52 s, p50 1.25 s, p90 1.96 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

# gguf_q4_k_m_free on dev

- Date: 2026-11-29; commit: `61901d6`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.734 | 0.703 to 0.763 | 777 |
| exact_match_calls | 0.882 | 0.852 to 0.906 | 574 |
| refusal_accuracy | 0.315 | 0.250 to 0.379 | 203 |
| false_refusal_rate | 0.023 | 0.011 to 0.035 | 574 |
| valid_json | 0.990 | 0.982 to 0.996 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 692 |

| Outcome | Examples |
|---|---|
| correct | 570 |
| false_refusal | 13 |
| invalid_output | 8 |
| missed_refusal | 136 |
| wrong_arguments | 50 |

Latency per request: mean 1.56 s, p50 1.51 s, p90 2.35 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

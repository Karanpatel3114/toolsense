# gguf_q4_k_m_constrained on dev

- Date: 2026-11-30; commit: `904a799`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.905 | 0.883 to 0.924 | 777 |
| exact_match_calls | 0.899 | 0.874 to 0.922 | 574 |
| refusal_accuracy | 0.921 | 0.883 to 0.956 | 203 |
| false_refusal_rate | 0.010 | 0.003 to 0.019 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 584 |

| Outcome | Examples |
|---|---|
| correct | 703 |
| false_refusal | 6 |
| missed_refusal | 16 |
| wrong_arguments | 52 |

Latency per request: mean 1.19 s, p50 1.28 s, p90 1.98 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

# gguf_q8_0_free on dev

- Date: 2026-11-29; commit: `61901d6`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.727 | 0.694 to 0.755 | 777 |
| exact_match_calls | 0.899 | 0.874 to 0.922 | 574 |
| refusal_accuracy | 0.241 | 0.185 to 0.300 | 203 |
| false_refusal_rate | 0.012 | 0.004 to 0.022 | 574 |
| valid_json | 0.974 | 0.963 to 0.986 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 701 |

| Outcome | Examples |
|---|---|
| correct | 565 |
| false_refusal | 7 |
| invalid_output | 20 |
| missed_refusal | 136 |
| wrong_arguments | 49 |

Latency per request: mean 1.75 s, p50 1.66 s, p90 2.52 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

# rank16 on dev

- Date: 2026-11-30; commit: `e105661`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.906 | 0.884 to 0.927 | 777 |
| exact_match_calls | 0.899 | 0.875 to 0.924 | 574 |
| refusal_accuracy | 0.926 | 0.889 to 0.959 | 203 |
| false_refusal_rate | 0.010 | 0.003 to 0.020 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 583 |

| Outcome | Examples |
|---|---|
| correct | 704 |
| false_refusal | 6 |
| missed_refusal | 15 |
| wrong_arguments | 52 |

Latency per request: mean 0.66 s, p50 0.61 s, p90 0.78 s (hardware: Kaggle T4 (1 GPU)).

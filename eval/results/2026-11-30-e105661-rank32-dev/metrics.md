# rank32 on dev

- Date: 2026-11-30; commit: `e105661`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.907 | 0.887 to 0.927 | 777 |
| exact_match_calls | 0.894 | 0.869 to 0.918 | 574 |
| refusal_accuracy | 0.946 | 0.913 to 0.975 | 203 |
| false_refusal_rate | 0.010 | 0.003 to 0.019 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 579 |

| Outcome | Examples |
|---|---|
| correct | 705 |
| false_refusal | 6 |
| missed_refusal | 11 |
| wrong_arguments | 55 |

Latency per request: mean 0.67 s, p50 0.61 s, p90 0.80 s (hardware: Kaggle T4 (1 GPU)).

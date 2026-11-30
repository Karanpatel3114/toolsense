# rank8 on dev

- Date: 2026-11-30; commit: `e105661`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.910 | 0.888 to 0.929 | 777 |
| exact_match_calls | 0.904 | 0.880 to 0.928 | 574 |
| refusal_accuracy | 0.926 | 0.889 to 0.960 | 203 |
| false_refusal_rate | 0.007 | 0.002 to 0.014 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 585 |

| Outcome | Examples |
|---|---|
| correct | 707 |
| false_refusal | 4 |
| missed_refusal | 15 |
| wrong_arguments | 51 |

Latency per request: mean 0.67 s, p50 0.60 s, p90 0.78 s (hardware: Kaggle T4 (1 GPU)).

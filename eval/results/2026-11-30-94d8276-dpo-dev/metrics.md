# dpo on dev

- Date: 2026-11-30; commit: `94d8276`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.900 | 0.878 to 0.919 | 777 |
| exact_match_calls | 0.883 | 0.856 to 0.909 | 574 |
| refusal_accuracy | 0.946 | 0.913 to 0.976 | 203 |
| false_refusal_rate | 0.017 | 0.007 to 0.029 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 575 |

| Outcome | Examples |
|---|---|
| correct | 699 |
| false_refusal | 10 |
| missed_refusal | 11 |
| wrong_arguments | 57 |

Latency per request: mean 0.66 s, p50 0.59 s, p90 0.77 s (hardware: Kaggle T4 (1 GPU)).

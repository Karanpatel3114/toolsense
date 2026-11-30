# dpo on test

- Date: 2026-11-30; commit: `f1867a0`; examples: 791

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.927 | 0.908 to 0.944 | 791 |
| exact_match_calls | 0.913 | 0.888 to 0.935 | 565 |
| refusal_accuracy | 0.960 | 0.934 to 0.982 | 226 |
| false_refusal_rate | 0.014 | 0.005 to 0.026 | 565 |
| valid_json | 1.000 | 1.000 to 1.000 | 791 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 566 |

| Outcome | Examples |
|---|---|
| correct | 733 |
| false_refusal | 8 |
| missed_refusal | 9 |
| wrong_arguments | 41 |

Latency per request: mean 0.72 s, p50 0.69 s, p90 0.86 s (hardware: Kaggle T4 (1 GPU)).

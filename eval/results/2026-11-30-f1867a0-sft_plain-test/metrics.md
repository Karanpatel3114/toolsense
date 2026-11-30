# sft_plain on test

- Date: 2026-11-30; commit: `f1867a0`; examples: 791

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.929 | 0.910 to 0.946 | 791 |
| exact_match_calls | 0.922 | 0.900 to 0.943 | 565 |
| refusal_accuracy | 0.947 | 0.915 to 0.972 | 226 |
| false_refusal_rate | 0.005 | 0.000 to 0.012 | 565 |
| valid_json | 1.000 | 1.000 to 1.000 | 791 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 574 |

| Outcome | Examples |
|---|---|
| correct | 735 |
| false_refusal | 3 |
| missed_refusal | 12 |
| wrong_arguments | 41 |

Latency per request: mean 0.72 s, p50 0.69 s, p90 0.87 s (hardware: Kaggle T4 (1 GPU)).

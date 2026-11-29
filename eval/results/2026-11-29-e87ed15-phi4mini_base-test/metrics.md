# phi4mini_base on test

- Date: 2026-11-29; commit: `e87ed15`; examples: 791

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.647 | 0.611 to 0.678 | 791 |
| exact_match_calls | 0.814 | 0.780 to 0.845 | 565 |
| refusal_accuracy | 0.230 | 0.176 to 0.283 | 226 |
| false_refusal_rate | 0.012 | 0.005 to 0.022 | 565 |
| valid_json | 0.934 | 0.918 to 0.951 | 791 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 681 |

| Outcome | Examples |
|---|---|
| correct | 512 |
| false_refusal | 7 |
| invalid_output | 52 |
| missed_refusal | 137 |
| wrong_arguments | 82 |
| wrong_function | 1 |

Latency per request: mean 0.74 s, p50 0.69 s, p90 0.88 s (hardware: Kaggle T4 (1 GPU)).

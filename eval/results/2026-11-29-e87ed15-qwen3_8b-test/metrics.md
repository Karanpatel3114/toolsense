# qwen3_8b on test

- Date: 2026-11-29; commit: `e87ed15`; examples: 791

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.657 | 0.623 to 0.689 | 791 |
| exact_match_calls | 0.880 | 0.852 to 0.906 | 565 |
| refusal_accuracy | 0.102 | 0.061 to 0.143 | 226 |
| false_refusal_rate | 0.000 | 0.000 to 0.000 | 565 |
| valid_json | 0.997 | 0.994 to 1.000 | 791 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 766 |

| Outcome | Examples |
|---|---|
| correct | 520 |
| invalid_output | 2 |
| missed_refusal | 203 |
| wrong_arguments | 66 |

Latency per request: mean 0.99 s, p50 0.91 s, p90 1.24 s (hardware: Kaggle T4 (1 GPU)).

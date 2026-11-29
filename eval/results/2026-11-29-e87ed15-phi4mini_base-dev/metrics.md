# phi4mini_base on dev

- Date: 2026-11-29; commit: `e87ed15`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.665 | 0.633 to 0.698 | 777 |
| exact_match_calls | 0.831 | 0.799 to 0.861 | 574 |
| refusal_accuracy | 0.197 | 0.142 to 0.251 | 203 |
| false_refusal_rate | 0.019 | 0.009 to 0.031 | 574 |
| valid_json | 0.897 | 0.875 to 0.918 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 648 |

| Outcome | Examples |
|---|---|
| correct | 517 |
| false_refusal | 11 |
| invalid_output | 80 |
| missed_refusal | 106 |
| wrong_arguments | 61 |
| wrong_function | 2 |

Latency per request: mean 0.86 s, p50 0.67 s, p90 1.36 s (hardware: Kaggle T4 (1 GPU)).

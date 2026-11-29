# qwen3_8b on dev

- Date: 2026-11-29; commit: `e87ed15`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.680 | 0.645 to 0.712 | 777 |
| exact_match_calls | 0.883 | 0.856 to 0.907 | 574 |
| refusal_accuracy | 0.103 | 0.066 to 0.147 | 203 |
| false_refusal_rate | 0.003 | 0.000 to 0.009 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 754 |

| Outcome | Examples |
|---|---|
| correct | 528 |
| false_refusal | 2 |
| missed_refusal | 182 |
| wrong_arguments | 65 |

Latency per request: mean 0.99 s, p50 0.94 s, p90 1.32 s (hardware: Kaggle T4 (1 GPU)).

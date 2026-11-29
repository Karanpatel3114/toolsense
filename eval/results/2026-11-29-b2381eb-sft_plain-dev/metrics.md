# sft_plain on dev

- Date: 2026-11-29; commit: `b2381eb`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.900 | 0.878 to 0.920 | 777 |
| exact_match_calls | 0.889 | 0.863 to 0.913 | 574 |
| refusal_accuracy | 0.931 | 0.896 to 0.963 | 203 |
| false_refusal_rate | 0.009 | 0.002 to 0.017 | 574 |
| valid_json | 0.999 | 0.996 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 582 |

| Outcome | Examples |
|---|---|
| correct | 699 |
| false_refusal | 5 |
| invalid_output | 1 |
| missed_refusal | 13 |
| wrong_arguments | 59 |

Latency per request: mean 0.66 s, p50 0.60 s, p90 0.76 s (hardware: Kaggle T4 (1 GPU)).

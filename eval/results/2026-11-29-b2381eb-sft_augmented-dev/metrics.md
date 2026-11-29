# sft_augmented on dev

- Date: 2026-11-29; commit: `b2381eb`; examples: 777

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.905 | 0.884 to 0.924 | 777 |
| exact_match_calls | 0.902 | 0.878 to 0.926 | 574 |
| refusal_accuracy | 0.911 | 0.870 to 0.948 | 203 |
| false_refusal_rate | 0.010 | 0.003 to 0.020 | 574 |
| valid_json | 1.000 | 1.000 to 1.000 | 777 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 586 |

| Outcome | Examples |
|---|---|
| correct | 703 |
| false_refusal | 6 |
| missed_refusal | 18 |
| wrong_arguments | 50 |

Latency per request: mean 0.65 s, p50 0.61 s, p90 0.77 s (hardware: Kaggle T4 (1 GPU)).

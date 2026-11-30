# sft_augmented on test

- Date: 2026-11-30; commit: `f1867a0`; examples: 791

| Metric | Value | 95% CI | n |
|---|---|---|---|
| exact_match | 0.933 | 0.915 to 0.949 | 791 |
| exact_match_calls | 0.929 | 0.908 to 0.948 | 565 |
| refusal_accuracy | 0.942 | 0.911 to 0.968 | 226 |
| false_refusal_rate | 0.002 | 0.000 to 0.005 | 565 |
| valid_json | 1.000 | 1.000 to 1.000 | 791 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 577 |

| Outcome | Examples |
|---|---|
| correct | 738 |
| false_refusal | 1 |
| missed_refusal | 13 |
| wrong_arguments | 39 |

Latency per request: mean 0.71 s, p50 0.68 s, p90 0.86 s (hardware: Kaggle T4 (1 GPU)).

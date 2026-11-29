# sft_augmented on bfcl_dev

- Date: 2026-11-29; commit: `b2381eb`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.833 | 0.733 to 0.917 | 60 |
| bfcl_multiple | 0.933 | 0.867 to 0.983 | 60 |
| bfcl_parallel | 0.383 | 0.267 to 0.500 | 60 |
| bfcl_parallel_multiple | 0.417 | 0.283 to 0.533 | 60 |
| bfcl_irrelevance | 0.900 | 0.817 to 0.967 | 60 |
| bfcl_overall | 0.693 | 0.647 to 0.737 | 300 |
| bfcl_ast_mean | 0.642 | 0.588 to 0.692 | 240 |
| valid_json | 0.970 | 0.950 to 0.987 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 350 |

| Outcome | Examples |
|---|---|
| called_a_tool | 6 |
| correct | 208 |
| invalid_output | 9 |
| parallel:cannot_find_match | 8 |
| simple_function_checker:missing_optional | 1 |
| simple_function_checker:missing_required | 3 |
| value_error:others | 5 |
| value_error:string | 4 |
| wrong_count | 56 |

Latency per request: mean 1.16 s, p50 0.92 s, p90 2.11 s (hardware: Kaggle T4 (1 GPU)).

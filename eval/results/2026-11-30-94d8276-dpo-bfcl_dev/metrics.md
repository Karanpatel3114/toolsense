# dpo on bfcl_dev

- Date: 2026-11-30; commit: `94d8276`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.917 | 0.850 to 0.983 | 60 |
| bfcl_multiple | 0.950 | 0.883 to 1.000 | 60 |
| bfcl_parallel | 0.433 | 0.317 to 0.550 | 60 |
| bfcl_parallel_multiple | 0.517 | 0.400 to 0.650 | 60 |
| bfcl_irrelevance | 0.833 | 0.733 to 0.917 | 60 |
| bfcl_overall | 0.730 | 0.683 to 0.777 | 300 |
| bfcl_ast_mean | 0.704 | 0.654 to 0.754 | 240 |
| valid_json | 0.993 | 0.983 to 1.000 | 300 |
| hallucinated_name_rate | 0.003 | 0.000 to 0.009 | 380 |

| Outcome | Examples |
|---|---|
| called_a_tool | 10 |
| correct | 219 |
| invalid_output | 2 |
| parallel:cannot_find_match | 12 |
| simple_function_checker:missing_optional | 1 |
| value_error:others | 4 |
| value_error:string | 3 |
| wrong_count | 49 |

Latency per request: mean 1.19 s, p50 0.93 s, p90 2.12 s (hardware: Kaggle T4 (1 GPU)).

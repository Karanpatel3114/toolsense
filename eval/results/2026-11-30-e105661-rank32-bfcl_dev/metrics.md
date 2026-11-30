# rank32 on bfcl_dev

- Date: 2026-11-30; commit: `e105661`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.883 | 0.800 to 0.950 | 60 |
| bfcl_multiple | 0.917 | 0.833 to 0.967 | 60 |
| bfcl_parallel | 0.550 | 0.417 to 0.667 | 60 |
| bfcl_parallel_multiple | 0.617 | 0.483 to 0.750 | 60 |
| bfcl_irrelevance | 0.750 | 0.633 to 0.850 | 60 |
| bfcl_overall | 0.743 | 0.693 to 0.787 | 300 |
| bfcl_ast_mean | 0.742 | 0.688 to 0.787 | 240 |
| valid_json | 0.990 | 0.977 to 1.000 | 300 |
| hallucinated_name_rate | 0.002 | 0.000 to 0.008 | 424 |

| Outcome | Examples |
|---|---|
| called_a_tool | 15 |
| correct | 223 |
| invalid_output | 3 |
| parallel:cannot_find_match | 15 |
| simple_function_checker:missing_optional | 2 |
| value_error:others | 6 |
| value_error:string | 4 |
| wrong_count | 32 |

Latency per request: mean 1.33 s, p50 0.96 s, p90 2.68 s (hardware: Kaggle T4 (1 GPU)).

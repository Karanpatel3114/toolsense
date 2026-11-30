# rank8 on bfcl_dev

- Date: 2026-11-30; commit: `e105661`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.750 | 0.633 to 0.850 | 60 |
| bfcl_multiple | 0.900 | 0.817 to 0.967 | 60 |
| bfcl_parallel | 0.633 | 0.500 to 0.750 | 60 |
| bfcl_parallel_multiple | 0.650 | 0.533 to 0.767 | 60 |
| bfcl_irrelevance | 0.800 | 0.700 to 0.883 | 60 |
| bfcl_overall | 0.747 | 0.697 to 0.790 | 300 |
| bfcl_ast_mean | 0.733 | 0.679 to 0.783 | 240 |
| valid_json | 0.987 | 0.973 to 0.997 | 300 |
| hallucinated_name_rate | 0.002 | 0.000 to 0.007 | 471 |

| Outcome | Examples |
|---|---|
| called_a_tool | 12 |
| correct | 224 |
| invalid_output | 4 |
| parallel:cannot_find_match | 34 |
| simple_function_checker:missing_optional | 2 |
| simple_function_checker:missing_required | 12 |
| value_error:others | 3 |
| value_error:string | 4 |
| wrong_count | 5 |

Latency per request: mean 1.35 s, p50 0.98 s, p90 2.75 s (hardware: Kaggle T4 (1 GPU)).

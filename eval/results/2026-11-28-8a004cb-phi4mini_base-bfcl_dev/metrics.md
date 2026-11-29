# phi4mini_base on bfcl_dev

- Date: 2026-11-28; commit: `8a004cb`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.417 | 0.300 to 0.533 | 60 |
| bfcl_multiple | 0.700 | 0.583 to 0.817 | 60 |
| bfcl_parallel | 0.483 | 0.367 to 0.617 | 60 |
| bfcl_parallel_multiple | 0.517 | 0.383 to 0.633 | 60 |
| bfcl_irrelevance | 0.600 | 0.467 to 0.700 | 60 |
| bfcl_overall | 0.543 | 0.490 to 0.593 | 300 |
| bfcl_ast_mean | 0.529 | 0.467 to 0.588 | 240 |
| valid_json | 0.877 | 0.837 to 0.913 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 445 |

| Outcome | Examples |
|---|---|
| called_a_tool | 4 |
| correct | 163 |
| invalid_output | 37 |
| parallel:cannot_find_match | 47 |
| simple_function_checker:missing_optional | 1 |
| simple_function_checker:missing_required | 34 |
| value_error:dict_value | 1 |
| value_error:others | 1 |
| value_error:string | 3 |
| wrong_count | 9 |

Latency per request: mean 1.74 s, p50 1.54 s, p90 2.99 s (hardware: Kaggle T4 (1 GPU)).

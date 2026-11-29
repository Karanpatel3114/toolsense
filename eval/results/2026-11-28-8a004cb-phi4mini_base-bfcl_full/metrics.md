# phi4mini_base on bfcl_full

- Date: 2026-11-28; commit: `8a004cb`; examples: 1240

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.427 | 0.383 to 0.475 | 400 |
| bfcl_multiple | 0.630 | 0.565 to 0.690 | 200 |
| bfcl_parallel | 0.485 | 0.420 to 0.555 | 200 |
| bfcl_parallel_multiple | 0.545 | 0.475 to 0.610 | 200 |
| bfcl_irrelevance | 0.629 | 0.567 to 0.688 | 240 |
| bfcl_overall | 0.543 | 0.516 to 0.571 | 1240 |
| bfcl_ast_mean | 0.522 | 0.491 to 0.556 | 1000 |
| valid_json | 0.858 | 0.840 to 0.877 | 1240 |
| hallucinated_name_rate | 0.001 | 0.000 to 0.002 | 1569 |

| Outcome | Examples |
|---|---|
| called_a_tool | 19 |
| correct | 654 |
| invalid_output | 176 |
| parallel:cannot_find_match | 146 |
| simple_function_checker:missing_optional | 1 |
| simple_function_checker:missing_required | 179 |
| simple_function_checker:wrong_func_name | 1 |
| type_error:nested | 3 |
| type_error:simple | 6 |
| value_error:dict_value | 1 |
| value_error:others | 7 |
| value_error:string | 13 |
| wrong_count | 34 |

Latency per request: mean 1.58 s, p50 1.29 s, p90 2.88 s (hardware: Kaggle T4 (1 GPU)).

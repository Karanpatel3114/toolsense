# qwen3_8b on bfcl_full

- Date: 2026-11-28; commit: `8a004cb`; examples: 1240

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.960 | 0.940 to 0.978 | 400 |
| bfcl_multiple | 0.930 | 0.895 to 0.965 | 200 |
| bfcl_parallel | 0.920 | 0.885 to 0.955 | 200 |
| bfcl_parallel_multiple | 0.900 | 0.860 to 0.940 | 200 |
| bfcl_irrelevance | 0.854 | 0.804 to 0.896 | 240 |
| bfcl_overall | 0.913 | 0.897 to 0.928 | 1240 |
| bfcl_ast_mean | 0.927 | 0.911 to 0.944 | 1000 |
| valid_json | 0.999 | 0.998 to 1.000 | 1240 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 1765 |

| Outcome | Examples |
|---|---|
| called_a_tool | 35 |
| correct | 1139 |
| invalid_output | 1 |
| parallel:cannot_find_match | 21 |
| simple_function_checker:missing_optional | 2 |
| simple_function_checker:wrong_func_name | 1 |
| type_error:nested | 4 |
| value_error:dict_value | 2 |
| value_error:list | 3 |
| value_error:others | 4 |
| value_error:string | 8 |
| wrong_count | 20 |

Latency per request: mean 1.46 s, p50 1.12 s, p90 2.93 s (hardware: Kaggle T4 (1 GPU)).

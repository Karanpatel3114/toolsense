# qwen3_8b on bfcl_dev

- Date: 2026-11-28; commit: `8a004cb`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.967 | 0.917 to 1.000 | 60 |
| bfcl_multiple | 0.950 | 0.883 to 1.000 | 60 |
| bfcl_parallel | 0.850 | 0.767 to 0.933 | 60 |
| bfcl_parallel_multiple | 0.900 | 0.817 to 0.967 | 60 |
| bfcl_irrelevance | 0.850 | 0.750 to 0.933 | 60 |
| bfcl_overall | 0.903 | 0.870 to 0.933 | 300 |
| bfcl_ast_mean | 0.917 | 0.883 to 0.950 | 240 |
| valid_json | 1.000 | 1.000 to 1.000 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 486 |

| Outcome | Examples |
|---|---|
| called_a_tool | 9 |
| correct | 271 |
| parallel:cannot_find_match | 9 |
| simple_function_checker:missing_optional | 1 |
| value_error:dict_value | 1 |
| value_error:others | 1 |
| value_error:string | 1 |
| wrong_count | 7 |

Latency per request: mean 1.63 s, p50 1.30 s, p90 3.16 s (hardware: Kaggle T4 (1 GPU)).

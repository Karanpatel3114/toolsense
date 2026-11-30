# gguf_f16_free on bfcl_dev

- Date: 2026-11-29; commit: `61901d6`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.917 | 0.850 to 0.983 | 60 |
| bfcl_multiple | 0.800 | 0.683 to 0.900 | 60 |
| bfcl_parallel | 0.783 | 0.683 to 0.883 | 60 |
| bfcl_parallel_multiple | 0.750 | 0.633 to 0.867 | 60 |
| bfcl_irrelevance | 0.767 | 0.650 to 0.867 | 60 |
| bfcl_overall | 0.803 | 0.757 to 0.843 | 300 |
| bfcl_ast_mean | 0.812 | 0.758 to 0.858 | 240 |
| valid_json | 0.950 | 0.923 to 0.973 | 300 |
| hallucinated_name_rate | 0.002 | 0.000 to 0.007 | 462 |

| Outcome | Examples |
|---|---|
| called_a_tool | 8 |
| correct | 241 |
| invalid_output | 15 |
| parallel:cannot_find_match | 17 |
| simple_function_checker:missing_optional | 2 |
| simple_function_checker:missing_required | 2 |
| value_error:others | 2 |
| value_error:string | 6 |
| wrong_count | 7 |

Latency per request: mean 3.87 s, p50 3.16 s, p90 7.30 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

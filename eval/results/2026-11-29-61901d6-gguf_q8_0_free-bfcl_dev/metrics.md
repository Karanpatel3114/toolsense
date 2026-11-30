# gguf_q8_0_free on bfcl_dev

- Date: 2026-11-29; commit: `61901d6`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.933 | 0.867 to 0.983 | 60 |
| bfcl_multiple | 0.850 | 0.750 to 0.933 | 60 |
| bfcl_parallel | 0.783 | 0.683 to 0.883 | 60 |
| bfcl_parallel_multiple | 0.767 | 0.667 to 0.867 | 60 |
| bfcl_irrelevance | 0.817 | 0.717 to 0.917 | 60 |
| bfcl_overall | 0.830 | 0.787 to 0.867 | 300 |
| bfcl_ast_mean | 0.833 | 0.783 to 0.875 | 240 |
| valid_json | 0.963 | 0.940 to 0.980 | 300 |
| hallucinated_name_rate | 0.002 | 0.000 to 0.007 | 465 |

| Outcome | Examples |
|---|---|
| called_a_tool | 8 |
| correct | 249 |
| invalid_output | 11 |
| parallel:cannot_find_match | 17 |
| simple_function_checker:missing_optional | 1 |
| simple_function_checker:missing_required | 2 |
| value_error:string | 5 |
| wrong_count | 7 |

Latency per request: mean 3.16 s, p50 2.63 s, p90 6.36 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

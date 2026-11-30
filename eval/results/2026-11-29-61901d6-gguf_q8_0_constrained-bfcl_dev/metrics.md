# gguf_q8_0_constrained on bfcl_dev

- Date: 2026-11-29; commit: `61901d6`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.933 | 0.867 to 0.983 | 60 |
| bfcl_multiple | 0.883 | 0.783 to 0.967 | 60 |
| bfcl_parallel | 0.783 | 0.683 to 0.883 | 60 |
| bfcl_parallel_multiple | 0.883 | 0.800 to 0.950 | 60 |
| bfcl_irrelevance | 0.833 | 0.733 to 0.917 | 60 |
| bfcl_overall | 0.863 | 0.820 to 0.900 | 300 |
| bfcl_ast_mean | 0.871 | 0.825 to 0.908 | 240 |
| valid_json | 1.000 | 1.000 to 1.000 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 489 |

| Outcome | Examples |
|---|---|
| called_a_tool | 10 |
| correct | 259 |
| parallel:cannot_find_match | 14 |
| simple_function_checker:missing_optional | 1 |
| value_error:others | 2 |
| value_error:string | 6 |
| wrong_count | 8 |

Latency per request: mean 3.05 s, p50 2.65 s, p90 6.29 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

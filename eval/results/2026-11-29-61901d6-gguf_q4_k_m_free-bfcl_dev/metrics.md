# gguf_q4_k_m_free on bfcl_dev

- Date: 2026-11-29; commit: `61901d6`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.850 | 0.750 to 0.933 | 60 |
| bfcl_multiple | 0.817 | 0.717 to 0.917 | 60 |
| bfcl_parallel | 0.733 | 0.617 to 0.833 | 60 |
| bfcl_parallel_multiple | 0.650 | 0.533 to 0.767 | 60 |
| bfcl_irrelevance | 0.900 | 0.817 to 0.967 | 60 |
| bfcl_overall | 0.790 | 0.747 to 0.830 | 300 |
| bfcl_ast_mean | 0.762 | 0.713 to 0.812 | 240 |
| valid_json | 0.973 | 0.953 to 0.990 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 467 |

| Outcome | Examples |
|---|---|
| called_a_tool | 5 |
| correct | 237 |
| invalid_output | 8 |
| parallel:cannot_find_match | 29 |
| simple_function_checker:missing_optional | 2 |
| simple_function_checker:missing_required | 7 |
| value_error:others | 3 |
| value_error:string | 3 |
| wrong_count | 6 |

Latency per request: mean 2.89 s, p50 2.43 s, p90 6.05 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

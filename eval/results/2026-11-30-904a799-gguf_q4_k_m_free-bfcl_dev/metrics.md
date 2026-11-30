# gguf_q4_k_m_free on bfcl_dev

- Date: 2026-11-30; commit: `904a799`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.883 | 0.800 to 0.950 | 60 |
| bfcl_multiple | 0.917 | 0.833 to 0.983 | 60 |
| bfcl_parallel | 0.600 | 0.467 to 0.717 | 60 |
| bfcl_parallel_multiple | 0.733 | 0.633 to 0.833 | 60 |
| bfcl_irrelevance | 0.850 | 0.750 to 0.933 | 60 |
| bfcl_overall | 0.797 | 0.753 to 0.840 | 300 |
| bfcl_ast_mean | 0.783 | 0.733 to 0.829 | 240 |
| valid_json | 0.987 | 0.973 to 0.997 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 423 |

| Outcome | Examples |
|---|---|
| called_a_tool | 9 |
| correct | 239 |
| invalid_output | 4 |
| parallel:cannot_find_match | 9 |
| simple_function_checker:missing_optional | 1 |
| value_error:others | 6 |
| value_error:string | 4 |
| wrong_count | 28 |

Latency per request: mean 2.29 s, p50 1.94 s, p90 4.44 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

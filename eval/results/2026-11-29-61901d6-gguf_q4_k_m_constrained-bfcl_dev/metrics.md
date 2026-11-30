# gguf_q4_k_m_constrained on bfcl_dev

- Date: 2026-11-29; commit: `61901d6`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.900 | 0.817 to 0.967 | 60 |
| bfcl_multiple | 0.917 | 0.833 to 0.967 | 60 |
| bfcl_parallel | 0.783 | 0.683 to 0.883 | 60 |
| bfcl_parallel_multiple | 0.883 | 0.800 to 0.967 | 60 |
| bfcl_irrelevance | 0.917 | 0.833 to 0.983 | 60 |
| bfcl_overall | 0.880 | 0.843 to 0.917 | 300 |
| bfcl_ast_mean | 0.871 | 0.829 to 0.912 | 240 |
| valid_json | 1.000 | 1.000 to 1.000 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 480 |

| Outcome | Examples |
|---|---|
| called_a_tool | 5 |
| correct | 264 |
| parallel:cannot_find_match | 12 |
| simple_function_checker:missing_optional | 2 |
| value_error:others | 3 |
| value_error:string | 4 |
| wrong_count | 10 |

Latency per request: mean 2.80 s, p50 2.41 s, p90 5.70 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

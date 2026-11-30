# gguf_q4_k_m_constrained on bfcl_dev

- Date: 2026-11-30; commit: `904a799`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.900 | 0.817 to 0.967 | 60 |
| bfcl_multiple | 0.933 | 0.867 to 0.983 | 60 |
| bfcl_parallel | 0.583 | 0.450 to 0.700 | 60 |
| bfcl_parallel_multiple | 0.750 | 0.650 to 0.850 | 60 |
| bfcl_irrelevance | 0.850 | 0.750 to 0.933 | 60 |
| bfcl_overall | 0.803 | 0.760 to 0.843 | 300 |
| bfcl_ast_mean | 0.792 | 0.742 to 0.838 | 240 |
| valid_json | 1.000 | 1.000 to 1.000 | 300 |
| hallucinated_name_rate | 0.000 | 0.000 to 0.000 | 425 |

| Outcome | Examples |
|---|---|
| called_a_tool | 9 |
| correct | 241 |
| parallel:cannot_find_match | 8 |
| simple_function_checker:missing_optional | 1 |
| value_error:others | 6 |
| value_error:string | 3 |
| wrong_count | 32 |

Latency per request: mean 2.26 s, p50 1.95 s, p90 4.43 s (hardware: Kaggle T4, llama.cpp CUDA, 4 slots).

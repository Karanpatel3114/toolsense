# rank16 on bfcl_dev

- Date: 2026-11-30; commit: `e105661`; examples: 300

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.850 | 0.767 to 0.933 | 60 |
| bfcl_multiple | 0.900 | 0.817 to 0.967 | 60 |
| bfcl_parallel | 0.567 | 0.433 to 0.683 | 60 |
| bfcl_parallel_multiple | 0.550 | 0.417 to 0.683 | 60 |
| bfcl_irrelevance | 0.800 | 0.700 to 0.883 | 60 |
| bfcl_overall | 0.733 | 0.687 to 0.780 | 300 |
| bfcl_ast_mean | 0.717 | 0.662 to 0.767 | 240 |
| valid_json | 0.990 | 0.977 to 1.000 | 300 |
| hallucinated_name_rate | 0.002 | 0.000 to 0.008 | 423 |

| Outcome | Examples |
|---|---|
| called_a_tool | 12 |
| correct | 220 |
| invalid_output | 3 |
| parallel:cannot_find_match | 19 |
| simple_function_checker:missing_optional | 2 |
| simple_function_checker:missing_required | 3 |
| value_error:others | 6 |
| value_error:string | 4 |
| wrong_count | 31 |

Latency per request: mean 1.31 s, p50 0.99 s, p90 2.76 s (hardware: Kaggle T4 (1 GPU)).

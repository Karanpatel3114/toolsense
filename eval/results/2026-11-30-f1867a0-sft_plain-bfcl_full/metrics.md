# sft_plain on bfcl_full

- Date: 2026-11-30; commit: `f1867a0`; examples: 1240

| Metric | Value | 95% CI | n |
|---|---|---|---|
| bfcl_simple_python | 0.910 | 0.882 to 0.940 | 400 |
| bfcl_multiple | 0.940 | 0.905 to 0.970 | 200 |
| bfcl_parallel | 0.440 | 0.370 to 0.510 | 200 |
| bfcl_parallel_multiple | 0.490 | 0.420 to 0.555 | 200 |
| bfcl_irrelevance | 0.758 | 0.700 to 0.808 | 240 |
| bfcl_overall | 0.708 | 0.682 to 0.733 | 1240 |
| bfcl_ast_mean | 0.695 | 0.667 to 0.723 | 1000 |
| valid_json | 0.994 | 0.990 to 0.998 | 1240 |
| hallucinated_name_rate | 0.002 | 0.000 to 0.005 | 1446 |

| Outcome | Examples |
|---|---|
| called_a_tool | 58 |
| correct | 920 |
| invalid_output | 7 |
| parallel:cannot_find_match | 28 |
| simple_function_checker:missing_optional | 2 |
| simple_function_checker:missing_required | 6 |
| type_error:nested | 4 |
| type_error:simple | 5 |
| value_error:list | 1 |
| value_error:others | 14 |
| value_error:string | 15 |
| wrong_count | 180 |

Latency per request: mean 1.09 s, p50 0.80 s, p90 2.01 s (hardware: Kaggle T4 (1 GPU)).

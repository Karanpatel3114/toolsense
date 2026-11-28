# BFCL checker validation

`toolsense.bfcl_checker` compared with BFCL's own `ast_checker` (bfcl-eval 2026.3.23) on 1000 questions (simple_python, multiple, parallel, parallel_multiple) and 28903 generated answers. Produced by `uv run python scripts/validate_bfcl_checker.py`.

**Disagreements: 0 of 28903.**

| Answer type | Answers | Judged valid by BFCL |
|---|---|---|
| alternative values | 2000 | 1968 |
| bool as int | 180 | 0 |
| bool flipped | 180 | 8 |
| dict extra key | 17 | 0 |
| dict key dropped | 17 | 0 |
| extra parameter | 1747 | 0 |
| float as int | 366 | 153 |
| float changed | 366 | 0 |
| gold | 1000 | 984 |
| int as float | 1575 | 2 |
| int as string | 1575 | 0 |
| int plus one | 1575 | 1 |
| list emptied | 312 | 10 |
| list reversed | 312 | 105 |
| list strings upper | 184 | 182 |
| no calls | 1000 | 0 |
| one call dropped | 1000 | 0 |
| one call duplicated | 1000 | 0 |
| optional given its first value | 54 | 0 |
| parallel reversed | 1000 | 983 |
| parameter dropped | 4763 | 552 |
| string as number | 2311 | 0 |
| string case and punctuation | 2311 | 2281 |
| wrong function name | 1747 | 0 |
| wrong string | 2311 | 0 |

Irrelevance questions are not compared: ToolSense deliberately requires a valid `[]` there, while BFCL accepts any output without a call, including unparseable text (D-029).

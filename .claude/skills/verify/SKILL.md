---
name: verify
description: Run every relevant check (lint, format, type checks, tests, and notebook and config validation) for the parts of the ToolSense repo that changed, and report a clear pass or fail. Use this before every commit, after any code change, and whenever the owner asks "does it work", "run the tests" or "check everything".
---

# Verify

Claude Code runs a skill named `verify` right before each commit. All checks are light and run on the Mac.

## What to run
```
uv run ruff check .
uv run ruff format --check .
uv run mypy src/toolsense
uv run pytest -q
```

Also, depending on what changed:
- **`notebooks/kaggle/`:** each notebook is valid JSON, starts with the preflight cell, has a `SMOKE` switch, installs `toolsense` at a pinned commit and libraries from `configs/pins.yaml` (after M4), writes results to `/kaggle/working/outputs/`, and contains no hard-coded tokens.
- **`configs/`:** every YAML file loads into its Pydantic model (the test suite covers this).
- **`.github/workflows/`:** the YAML parses, and the gate script runs on the fake model locally.

Early in M0 some tools won't exist yet. Run whatever is set up, and say which checks were skipped and why.

## Rules
- Report each check as pass or fail, with the key error lines.
- Never mark a failing run as passing. Never skip, delete or loosen a test to get green.
- Never run training or model inference here.
- Finish with `VERIFY: PASS` or `VERIFY: FAIL (<which checks>)`.

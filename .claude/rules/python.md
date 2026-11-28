---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
  - "app/**/*.py"
  - "ci/**/*.py"
---
# Python rules

- Develop on Python 3.12 with uv, but stay compatible with Python >=3.11 (no 3.12-only syntax), because Kaggle may run 3.11 (docs/decisions.md D-015). Type hints everywhere. mypy passes on `src/toolsense`. ruff for lint and format.
- Pydantic v2 models for configs, tool schemas, examples, predictions, metrics and every API input and output.
- Configs are YAML in `configs/`, loaded into Pydantic models. No hyperparameters, thresholds, model IDs or paths inline.
- `pathlib` for paths; the logging module, never `print`, in package code.
- Heavy imports (torch, transformers, unsloth, trl, peft, llama_cpp) happen only inside GPU or serving entry points, so unit tests and the Mac never load them.
- **One prompt format and one parser for every model:** tools go in the system message as a JSON list, and the model must answer with a JSON array of calls (`[{"name": ..., "arguments": {...}}]`) or `[]` when no tool fits. `toolsense.prompting` builds prompts with the tokenizer's own chat template, and `toolsense.parsing` is the only parser.
- The same package code runs on the Mac (tests) and inside Kaggle notebooks (installed from GitHub at a pinned commit). Notebooks call package functions; they don't contain training logic themselves.

## Tests
- pytest, one file per module, offline, with tiny handmade fixtures and a `FakeModel` that returns scripted outputs.
- Never download models or large datasets in unit tests.
- Use Hypothesis property tests for augmentation invariants and the metrics.
- The whole suite runs in under 60 seconds.

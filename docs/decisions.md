# Decision log

One entry per choice with real alternatives. Newest at the bottom. Format: context, decision, alternatives, consequences.

## D-001: Phi-4-mini-instruct (3.8B, MIT) as the base model
- **Context:** we need a small model that fits QLoRA on a free T4, has a permissive license, and has room to improve at tool calling.
- **Decision:** Phi-4-mini-instruct. Its model card notes that it can hallucinate function names, which gives a measurable target.
- **Alternatives:** Qwen3-1.7B (faster, but less comparable to Phi-3-mini projects); Qwen3-4B (already strong, so smaller gains); Gemma (custom license, excluded).
- **Consequences:** training runs of about 2-3 hours on a T4. Qwen3-1.7B is the fallback if training is too slow.

## D-002: Glaive function-calling v2 as training data
- **Decision:** Apache 2.0 and about 100,000 examples. Converted, filtered and split by tool set.
- **Consequences:** a large, legally clean source. Its quality varies, so the filtering and filter report matter.

## D-003: BFCL as the benchmark
- **Decision:** the standard public tool-calling benchmark (Apache 2.0), single-turn categories, scored by its AST checker.
- **Alternatives:** BERTScore or ROUGE (they measure text similarity, not correctness); only our own test set (less comparable).

## D-004: One JSON prompt format for every model
- **Decision:** tools in the system message as JSON, and answers as a JSON array of calls, or `[]`, built with each model's own chat template.
- **Consequences:** fair comparisons and one parser. Models' native tool formats might score differently, which the README notes.

## D-005: Splits grouped by tool set
- **Decision:** split by a hash of each example's tool set, so no schema appears in two splits.
- **Consequences:** an honest test of generalizing to unseen tools.

## D-006: Kaggle notebooks run in the browser, with preflight and smoke mode
- **Context:** the previous project's Kaggle jobs failed repeatedly.
- **Decision:** the owner imports each notebook and clicks Run All. Every notebook has a fail-fast preflight cell and smoke mode, versions are pinned after M4, and the notebook-checker subagent reviews it first.
- **Consequences:** problems surface within minutes, at little GPU cost.

## D-007: Unsloth for QLoRA
- **Decision:** Unsloth on top of transformers, PEFT and TRL, for speed and memory savings on the T4 and its Phi-4-mini support.
- **Alternatives:** plain transformers, PEFT and TRL (the fallback if Unsloth conflicts with pinned versions).

## D-008: GGUF with llama.cpp for serving, with constrained decoding
- **Decision:** a Q4_K_M GGUF on CPU through llama-cpp-python, with JSON-schema-constrained generation and validation.
- **Consequences:** a free, always-on demo. The constrained-decoding study uses the same engine.

## D-009: Streamlit and FastAPI on one free Hugging Face Space
- **Decision:** a Docker Space on free CPU, with Streamlit public and FastAPI internal.

## D-010: Langfuse and a PSI drift monitor instead of Evidently
- **Decision:** Langfuse (MIT, free Hobby tier with no card) for tracing through OpenTelemetry, plus our own Population Stability Index drift report on a Streamlit page.
- **Alternatives:** Evidently (replaced, at the owner's request); Arize Phoenix (Elastic License 2.0, which isn't OSI open source, so excluded).

## D-011: A local MLflow model registry
- **Decision:** MLflow with a SQLite backend on the Mac, with versions pointing to Hub revisions. No hosted MLflow.

## D-012: DPO on the model's own mistakes
- **Decision:** rejected outputs are the SFT model's wrong calls on train prompts, chosen outputs are the gold calls, trained with TRL's DPOTrainer through Unsloth.
- **Consequences:** it targets real failure modes. It's an extra, after the core.

## D-013: A golden-set CI evaluation gate
- **Decision:** 50 dev examples, run with the production Q4 GGUF on GitHub's free runners, block merges below the threshold.

## D-014: Free services and permissive licenses only
- **Decision:** see .claude/rules/costs-and-licenses.md. No payment methods, no upgrades, no paid APIs, no closed-model outputs.

## D-015: Develop on Python 3.12, but let the package install on 3.11 and newer
- **Context:** the Mac uses Python 3.12 through uv, but Kaggle's notebook image may run a different Python version, and the package must install there from GitHub.
- **Decision:** `requires-python = ">=3.11"`, ruff and mypy target 3.11, and no 3.12-only syntax. Runtime dependency minimums are kept loose (for example `pydantic>=2.7`) so installing toolsense on Kaggle doesn't force upgrades of its preinstalled libraries. `uv.lock` still pins exact versions for the Mac and CI.
- **Alternatives:** require exactly 3.12 (simpler, but installs could fail on Kaggle); support 3.10 too (no need, extra friction).
- **Consequences:** one package runs in both places. Exact Kaggle library versions are pinned separately in `configs/pins.yaml` after M4.

---

## Run log
Every Kaggle failure and its fix, so it never happens twice (see the `kaggle-debug` skill).

| Date | Notebook | Problem | Fix (commit) |
|---|---|---|---|
| | | | |

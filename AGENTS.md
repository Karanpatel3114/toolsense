# AGENTS.md

Instructions for AI coding agents (Codex, Cursor, Copilot and others) working on ToolSense.

CLAUDE.md is the single source of truth. Read it and `.claude/rules/` before changing code. The essentials:

- One task at a time from `docs/PLAN.md`. One task = one small conventional commit with passing checks.
- Free tools only, with no payment methods, upgrades or paid APIs. Permissive licenses only, credited, and no closed-model outputs.
- GPU work happens only in Kaggle notebooks with a preflight cell, a smoke mode and checkpoints. Never on the owner's laptop.
- Splits are grouped by tool set. The test split is used only at the baseline and the final evaluation.
- No secrets, weights, adapters, GGUF files or raw data in git.

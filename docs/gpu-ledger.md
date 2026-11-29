# GPU hours ledger

Every Kaggle run gets one line, added right after it ends. Everything here is free.

## Budget
- Kaggle: about 30 free GPU hours a week on T4s (check the exact quota in your Kaggle settings).
- Planned total: about 25 GPU hours over 2-3 weeks (docs/PLAN.md).
- Rule: never start a full run if the week's remaining quota would drop below 5 hours. Wait for the reset instead.

## Runs
| Date | Task | Notebook | Mode (smoke or full) | Hours | Quota left this week | Result | Commit |
|---|---|---|---|---|---|---|---|
| 2026-11-28 | M4.2 | 01_preflight | interactive (no training) | ~0.1 | ~24.5 h (5:20 used before this run) | Passed: T4, secrets, Hub, disk; Python 3.13, torch 2.11.0+cu130, transformers 5.17.0, trl 1.15.0, peft 0.21.2, bitsandbytes 0.50.2, unsloth 2026.11.12 import together. A background (commit) run sat queued for about an hour and was cancelled; ran in the editor instead | e4d0acc |
| 2026-11-28 | M4.3 | 02_smoke | smoke (interactive) | ~0.1 | ~24.4 h | Passed: 200 examples x 20 steps in 2.2 min (~6.6 s/step, so 1,000 steps is about 1.8 h), loss 0.167, adapter saved and reloaded, 20/20 dev answers valid JSON; versions now in configs/pins.yaml | 12ca47f |
| | | | | | | | |

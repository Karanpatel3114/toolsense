---
name: kaggle-debug
description: Diagnose and fix a failed or stuck ToolSense Kaggle notebook run from the error message, log or screenshot the owner provides (out-of-memory, version conflicts, missing secrets, no GPU, timeouts, chat-template or tokenizer errors, Hub upload failures), explain it in plain language, fix it in the repo as its own commit, and get the smoke run passing again. Use this whenever the owner pastes a Kaggle error, says a notebook failed or crashed, or a run takes far longer than expected.
---

# Kaggle debug

Stay calm, and be precise. Most failures fall into a few known types.

## Steps
1. Ask for (or read) the exact error and the cell where it happened. Don't guess from a summary.
2. Classify it:

| Type | Typical signs | Usual fix |
|---|---|---|
| No GPU | `CUDA not available`, preflight stops | Turn on the T4 x2 accelerator, and check the phone is verified |
| Version conflict | ImportError, an "undefined symbol", pip resolver errors | Use the exact versions in `configs/pins.yaml`, restart the session, then re-run |
| Out of memory | `CUDA out of memory` | Lower the batch size or sequence length, raise gradient accumulation, and confirm 4-bit loading and gradient checkpointing |
| Missing secret | KeyError from the secrets client, or 401 from the Hub or W&B | Attach the secret under Add-ons → Secrets for this notebook |
| No internet | Connection errors during install or download | Turn Internet on in the notebook settings |
| Template or format | Tokenizer or chat-template errors, empty generations, unparseable outputs | Check `toolsense.prompting` against the model's chat template with a unit test, and run a 5-example generation in smoke mode |
| Timeout or slowness | The session ends, or steps per second are far below the estimate | Use smoke-mode timing to re-estimate, shorten the run, and confirm checkpoints and resume work |
| Hub upload | 403 or 404 | Fix the token permissions (write access to this repo), and confirm the repo exists and is private |

3. Explain the cause to the owner in 2 or 3 plain sentences.
4. Fix it in the package or the notebook, add a test if the bug was in package code, and commit it with `commit-step` as `fix(notebooks): ...` or `fix(<module>): ...`.
5. Re-run in **smoke mode** before any full run.
6. Record the failure and fix in docs/decisions.md under "Run log", so it never happens twice.

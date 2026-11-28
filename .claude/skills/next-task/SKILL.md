---
name: next-task
description: Pick up the next unchecked task in docs/PLAN.md and take it all the way from plan to a verified, approved, pushed commit, preparing a checked Kaggle notebook when the task needs a GPU. Use this whenever the owner says "next task", "continue", "keep going", "what's next", starts a new work session, or names a task ID like M6.2, even if they don't mention the plan.
---

# Next task

ToolSense is built one task at a time. Each task in docs/PLAN.md becomes exactly one commit.

## Steps

1. **Find the task.** Read docs/PLAN.md. Take the first unchecked task, or the task ID the owner named. If it is the first task of a milestone, create the milestone branch from an up-to-date `main`. Never start M8 or later until M7 is merged and v0.1 is tagged.
2. **Explain it plainly.** In 2 or 3 sentences, say what this task does and why it matters, as if to a smart non-expert.
3. **Plan.** List the files you will change, the tests you will add, **where it runs (Mac or a Kaggle notebook)**, the estimated GPU hours, any risks, and the commit message from PLAN.md. If the task touches splits, the evaluation, training configs or the test set, wait for the owner's OK.
4. **Implement the smallest complete change.** Write tests first where practical. Follow `.claude/rules/`.
5. **GPU work.** Use the `kaggle-notebook` skill: write or update the notebook, run the `notebook-checker` subagent, then hand it to the owner with clear run instructions. **Smoke mode first, always.** Wait for the owner to report back, and use `kaggle-debug` if anything fails.
6. **Verify.** Run `verify` and fix problems until everything passes. Never weaken a test to pass.
7. **Audit experiments.** Run the `experiment-auditor` subagent before each training run's full mode and after each evaluation.
8. **Update docs in the same commit:** tick the task in docs/PLAN.md, add a docs/decisions.md entry for any choice with alternatives, and add a docs/gpu-ledger.md line for any Kaggle run.
9. **Commit** with `commit-step`, which asks for approval and pushes.
10. **Report** in plain language: what now works, how to see it, and the next task.

## Stop and ask when
- The task is ambiguous or conflicts with docs/SPEC.md or a rule.
- The change is growing past about 300 lines. Propose a split instead.
- A key or account is missing (Kaggle, Hugging Face, Weights & Biases, Langfuse).
- A Kaggle run would exceed 6 hours, or the weekly GPU quota left would drop below 5 hours.

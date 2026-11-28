# Working on ToolSense with Claude Code

## Accounts (all free, no card anywhere)
| When | Account | What to do |
|---|---|---|
| Before M1 | **Hugging Face** | Create a fine-grained access token with **write** access to your own repos. Put it in `.env` as `HF_TOKEN` (Claude creates `.env.example` in M0.3) |
| Before M4 | **Kaggle** | Already set up, with your phone verified. In any notebook, open **Add-ons → Secrets** and add `HF_TOKEN` and `WANDB_API_KEY` |
| Before M4 | **Weights & Biases** | Sign up at wandb.ai, and copy your key from wandb.ai/authorize into `.env` and Kaggle Secrets |
| Before M11 | **Langfuse** | Sign up at langfuse.com on the free **Hobby** plan (no card). Create a project and copy its public and secret keys into `.env` (Claude will tell you when) |

## Start of a session
1. Open the `toolsense` folder in VS Code and start Claude Code.
2. First message: `Read CLAUDE.md and docs/PLAN.md, then run /next-task.`

## For each task
1. Read Claude's plain-language explanation and plan.
2. Let Claude implement it and run `/verify`.
3. Review the diff, and ask "explain this" until you could explain it yourself.
4. Approve the commit. It's pushed straight away.

## Running a Kaggle notebook (the only GPU step)
Claude can also push and run notebooks with the official Kaggle CLI (D-030): put your Kaggle API token at `~/.kaggle/kaggle.json` yourself, and attach the secrets once per notebook in the browser. Otherwise, follow these steps.

1. Claude tells you which notebook to run, the expected time, and that the notebook-checker said READY.
2. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and upload the file from `notebooks/kaggle/` in your project folder.
3. In the right panel: **Accelerator → GPU T4 x2**, **Internet → On**. Under **Add-ons → Secrets**, attach `HF_TOKEN` and `WANDB_API_KEY`.
4. Keep `SMOKE = True` and click **Run All**. Wait (about 20 minutes or less).
5. Copy the last cell's summary, or screenshot any error, and paste it to Claude.
6. Only when smoke mode passes: set `SMOKE = False` and click **Run All** again.
7. When it's done, paste the summary to Claude. If anything fails, paste the error, and Claude fixes it with `kaggle-debug`.
8. Click **Stop session** when finished, because idle sessions still use your weekly GPU hours.

## End of a milestone
1. Ask for the `code-reviewer` subagent, plus the `experiment-auditor` for M5, M6 and M8 to M12.
2. Open the pull request, wait for CI, and merge without squashing.
3. Write 5 lines in `docs/notes/<milestone>.md`: what you built, the hardest problem, how you solved it, one number, and what you'd change.

## Pace
- Core (M0-M7) takes about 1.5-2 weeks, extras (M8-M11) about 1 week, and the release (M12) about 2 days.
- **Finals come first in December.** Pause at a milestone boundary if needed. Nothing is lost.

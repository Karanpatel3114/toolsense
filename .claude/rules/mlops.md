---
paths:
  - "src/toolsense/registry/**"
  - "ci/**"
  - ".github/**"
---
# MLOps rules

## Weights & Biases
- Every training run logs its config, git commit, seed, loss curves and dev metrics to the free personal tier. Hyperparameter-study runs share one W&B group so they can be compared.

## MLflow model registry (local, free)
- MLflow runs locally on the Mac with a SQLite backend (`mlflow.db`, gitignored). No server, no cloud.
- Each model version is registered with its Hugging Face Hub repo and revision as the source, its dev and test metrics, and its config. Only the best version is moved to the "production" stage or alias, and the reason is recorded in docs/decisions.md.
- Weights are never stored in MLflow; it points to the Hub.

## CI evaluation gate (GitHub Actions, free on a public repo)
- **Every pull request:** lint, type checks and unit tests.
- **Pull requests that change `src/toolsense/prompting`, `parsing`, `serve`, `configs/` or the model revision:** also run the **golden set**, 50 fixed examples from the dev split in `ci/golden.jsonl`, using the production Q4 GGUF on the runner's CPU, and fail if exact match drops below the threshold in `ci/thresholds.yaml`.
- Cache the GGUF with `actions/cache`, keyed on the model revision. The gate must finish in under 15 minutes.
- Thresholds change only in a commit that explains why.

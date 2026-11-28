# Security rules

- Secrets (Hugging Face token, Weights & Biases key, Langfuse keys, kaggle.json) are never committed or printed. Locally they live in `.env` or `~/.kaggle/`, on Kaggle in Kaggle Secrets, on the Space in Space secrets, and in CI in GitHub Actions secrets (only if needed).
- Use a fine-grained Hugging Face token with write access only to this project's repos, and revoke it when the project is finished.
- Keep `.env.example` complete, with dummy values and a comment for each variable.
- Hugging Face model and dataset repos stay private until the release milestone.
- Pin dependencies with `uv.lock`, and pin notebook libraries in `configs/pins.yaml`.
- The demo never executes tool calls. It only displays them. There are no network calls, file access or shell from model output.
- Run secret scanning (gitleaks) on the full history before making anything public.

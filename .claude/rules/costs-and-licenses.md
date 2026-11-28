# Cost and license rules

The owner wants zero cost and zero legal risk.

## Free services only
| Service | Plan | Rule |
|---|---|---|
| Kaggle | Free GPUs (about 30 hours a week on T4s) | Track every run in docs/gpu-ledger.md |
| Hugging Face | Free account: 100 GB private storage, up to 2 free ZeroGPU Gradio Spaces | No paid hardware, no PRO, and no payment method on the account. Docker and CPU Gradio Spaces now need PRO, so don't use them (D-018) |
| Weights & Biases | Free personal tier | No paid plan |
| Langfuse | Free Hobby cloud tier (no card) | If usage nears the limit, sample traces instead of upgrading |
| GitHub and Actions | Free for public repositories | Keep the repo public |
| MLflow | Open source, local | No hosted MLflow |

**Never** add a payment method, start a trial that needs a card, upgrade a plan, or call a paid API. If a free limit is reached, reduce usage or wait.

## Licenses
| Item | License | Use |
|---|---|---|
| Phi-4-mini-instruct (Microsoft) | MIT | Base model; keep its license and notice in the released model |
| Qwen3-8B (Alibaba) | Apache 2.0 | Evaluation-only reference |
| Glaive function-calling v2 | Apache 2.0 | Training data |
| BFCL data and code (Gorilla, UC Berkeley) | Apache 2.0 | Evaluation |
| Unsloth, TRL, transformers, PEFT, datasets, bitsandbytes, llama.cpp / llama-cpp-python, MLflow, Gradio, FastAPI | Open source (Apache 2.0 or MIT) | Tooling |
| unsloth-zoo (installed by Unsloth) | LGPL-3.0 | Used unmodified at runtime on Kaggle only, never vendored or redistributed |
| Hypothesis | MPL-2.0 | Test-only dependency, used unmodified |
| Langfuse SDK | MIT | Monitoring |

- Confirm each license on its official page in M0, and record it in docs/data.md and docs/decisions.md.
- Credit the datasets, base model and benchmark in the README, the model card and the demo.
- **No closed-model outputs** (Gemini, OpenAI or others) as training data, labels, judges or paraphrases.
- No personal data, no scraped data, no real company data. The demo's tool sets are invented examples.
- The project is non-commercial. Don't sell it or its outputs.

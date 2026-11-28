# ToolSense: build plan

Each task is one commit, using the message shown. Work top to bottom with the `next-task` skill. Each milestone has its own branch and pull request. Tick a task's box in the same commit that completes it.

GPU tasks are marked **(Kaggle, ~Xh)**. Claude prepares and checks the notebook, and the owner runs it in the browser: **smoke mode first, then full mode**.

## GPU budget (free Kaggle T4, about 30 hours a week)

| Milestone | Estimate |
|---|---|
| M4 preflight and smoke run | 0.5 h |
| M5 baselines (Phi-4-mini and Qwen3-8B) | 4 h |
| M6 SFT plain, SFT augmented, and dev evaluation | 6.5 h |
| M7 GGUF export | 0.5 h |
| M8 constrained decoding and quantization | 1 h of GPU (GGUF tests run on Kaggle CPU, which doesn't use GPU quota) |
| M9 LoRA rank study | 4 h |
| M10 DPO (collection, training, evaluation) | 3 h |
| M12 final evaluation | 2 h |
| Buffer for reruns | 3.5 h |
| **Total** | **about 25 GPU hours over 2-3 weeks** |

Every run gets a line in docs/gpu-ledger.md.

**Resume checkpoints:**
- After M7 (v0.1, core complete), ToolSense goes on the resumes.
- After M12 (v1.0), update the resumes with the final numbers and the extras.

---

## CORE

## M0: Bootstrap (branch `m0-bootstrap`)
M0.1 is the repository's first commit, made directly on `main`. Create `m0-bootstrap` from `main` after it.

- [x] M0.1 `chore: add project spec, plan and Claude Code configuration`
- [x] M0.2 `build: initialize uv project with Python 3.12, ruff, mypy and pytest`
- [x] M0.3 `chore: add env example and YAML config loading`
- [x] M0.4 `ci: add GitHub Actions workflow for lint, types and tests`
- [x] M0.5 `docs: add README skeleton, MIT license and credits`
- [x] M0.6 `docs(decisions): confirm licenses and free-tier terms for every dependency and service`

## M1: Data (branch `m1-data`)
Done when: Glaive v2 is converted, filtered and split by tool name (D-020), with tests and a private Hub dataset.

- [x] M1.1 `feat(data): load Glaive function-calling v2 at a pinned revision`
- [x] M1.2 `feat(data): convert conversations to the unified tools, messages and calls format`
- [x] M1.3 `feat(data): filter invalid, duplicate and over-length examples with a report`
- [x] M1.4 `feat(data): split train, dev and test grouped by tool name`
- [x] M1.5 `test(data): add conversion, filtering and split-leakage tests`
- [x] M1.6 `chore(data): publish processed splits to a private Hub dataset with a draft dataset card`

## M2: Augmentation (branch `m2-augment`)
Done when: four augmentations pass their invariant tests, and plain and augmented training sets of equal size exist.

- [x] M2.1 `feat(augment): add schema perturbation`
- [x] M2.2 `feat(augment): add distractor tools`
- [x] M2.3 `feat(augment): add consistent value swapping`
- [x] M2.4 `feat(augment): add refusal examples`
- [x] M2.5 `test(augment): add property tests for augmentation invariants`
- [x] M2.6 `chore(augment): build plain and augmented training sets of equal size with a report`

## M3: Prompting, parsing, metrics and BFCL (branch `m3-eval-harness`)
Done when: any predictions file can be scored on our splits and BFCL with all metrics and confidence intervals, and the golden set exists.

- [x] M3.1 `feat(prompting): build prompts with the chat template and a tools system message`
- [x] M3.2 `feat(parsing): parse model output into calls with strict JSON and schema checks`
- [x] M3.3 `feat(metrics): add exact match, hallucinated-name, valid-JSON and refusal metrics with confidence intervals`
- [x] M3.4 `feat(bfcl): load pinned BFCL single-turn categories into our format`
- [x] M3.5 `feat(bfcl): score predictions with BFCL's AST checker or a validated equivalent`
- [x] M3.6 `feat(evaluate): add an entry point that scores any predictions folder`
- [x] M3.7 `feat(ci): create the 50-example golden set from dev`
- [x] M3.8 `test(metrics): add property tests for parsing and metrics`

## M4: Kaggle foundation (branch `m4-kaggle`)
Done when: a preflight notebook and a 20-minute smoke training run both pass on Kaggle, and library versions are pinned.

- [x] M4.1 `feat(train): add Unsloth QLoRA SFT and generation entry points with smoke mode`
- [x] M4.2 `feat(notebooks): add the preflight notebook` **(Kaggle, ~0.1h)**
- [x] M4.3 `feat(notebooks): add the smoke notebook for tiny training, saving, reloading and generation` **(Kaggle, ~0.4h)**
- [x] M4.4 `chore(configs): pin the library versions proven by the smoke run`
- [x] M4.5 `docs(decisions): record the Kaggle setup, pins and smoke results`

## M5: Baselines (branch `m5-baselines`)
Done when: base Phi-4-mini and Qwen3-8B have dev, test and BFCL results.

- [x] M5.1 `feat(notebooks): add the evaluation notebook for any model and split`
- [ ] M5.2 `chore(eval): evaluate base Phi-4-mini on dev, test and BFCL` **(Kaggle, ~2h)**
- [ ] M5.3 `chore(eval): evaluate Qwen3-8B zero-shot as the larger reference` **(Kaggle, ~2h)**
- [ ] M5.4 `docs(eval): record baseline results and error types`

## M6: Supervised fine-tuning and the augmentation ablation (branch `m6-sft`)
Done when: plain and augmented SFT models are trained with the same steps and compared on dev, and the better one is chosen.

- [ ] M6.1 `feat(notebooks): add the SFT notebook with W&B logging, checkpoints and resume`
- [ ] M6.2 `chore(train): train SFT on the plain set` **(Kaggle, ~2.5h)**
- [ ] M6.3 `chore(train): train SFT on the augmented set with the same steps` **(Kaggle, ~2.5h)**
- [ ] M6.4 `chore(eval): compare plain and augmented SFT on dev` **(Kaggle, ~1.5h)**
- [ ] M6.5 `docs(decisions): record the augmentation ablation and choose the model`

## M7: Core demo and the v0.1 release (branch `m7-demo`)
Done when: the live demo runs the fine-tuned model with validated, schema-constrained output on a free ZeroGPU Gradio Space (D-018), and v0.1 is tagged. **Add ToolSense to the resumes now.**

- [ ] M7.1 `feat(notebooks): merge the adapter and export GGUF (Q4_K_M, Q8_0) to the Hub` **(Kaggle, ~0.5h)**
- [ ] M7.2 `feat(serve): add the FastAPI service with llama-cpp-python and schema-constrained output`
- [ ] M7.3 `feat(serve): validate calls against the request's tools and limit requests`
- [ ] M7.4 `feat(app): add the Gradio demo with sample business tool sets`
- [ ] M7.5 `build(app): add the Dockerfile to run the API service locally`
- [ ] M7.6 `build: deploy the demo to a free ZeroGPU Gradio Space`
- [ ] M7.7 `docs: write the README with core results and release v0.1`

---

## EXTRAS (start only after v0.1)

## M8: Constrained decoding and quantization (branch `m8-studies`)
- [ ] M8.1 `feat(evaluate): add schema-constrained generation with llama.cpp to the evaluation entry point`
- [ ] M8.2 `chore(eval): measure valid JSON and accuracy with and without constraints` **(Kaggle CPU)**
- [ ] M8.3 `feat(notebooks): add the quantization study (fp16, Q8_0, Q4_K_M) for accuracy, latency and memory` **(Kaggle, ~1h GPU plus CPU)**
- [ ] M8.4 `docs(eval): record the constrained-decoding and quantization results`

## M9: Hyperparameter study and MLflow registry (branch `m9-registry`)
- [ ] M9.1 `chore(train): run LoRA rank 8, 16 and 32 on a fixed subset grouped in W&B` **(Kaggle, ~4h)**
- [ ] M9.2 `feat(registry): add a local MLflow registry pointing to Hub revisions`
- [ ] M9.3 `chore(registry): register every model version with metrics and promote the best`
- [ ] M9.4 `docs(decisions): record the rank study and promotion reasons`

## M10: DPO on the model's own mistakes (branch `m10-dpo`)
- [ ] M10.1 `feat(dpo): collect the SFT model's wrong calls on train prompts` **(Kaggle, ~1h)**
- [ ] M10.2 `feat(dpo): build chosen and rejected pairs with a report`
- [ ] M10.3 `feat(dpo): add the DPO training entry point and notebook`
- [ ] M10.4 `chore(dpo): train DPO and compare it with SFT on dev` **(Kaggle, ~2h)**
- [ ] M10.5 `docs(decisions): record the DPO results and update the production model if better`

## M11: Monitoring and the CI gate (branch `m11-mlops`)
- [ ] M11.1 `feat(monitor): add Langfuse tracing through OpenTelemetry with masking`
- [ ] M11.2 `feat(monitor): add the PSI drift monitor against training statistics`
- [ ] M11.3 `feat(app): add the Monitoring tab to the Gradio demo`
- [ ] M11.4 `ci: add the golden-set evaluation gate with a cached GGUF`
- [ ] M11.5 `docs: document monitoring and the CI gate`

## M12: Final evaluation and the v1.0 release (branch `m12-release`)
- [ ] M12.1 `chore(eval): run the final test and full BFCL evaluation of the production model` **(Kaggle, ~2h)**
- [ ] M12.2 `docs: finalize the model card and dataset card`
- [ ] M12.3 `chore: secret-scan the history and make the Hub repos public`
- [ ] M12.4 `docs: write the final README with results tables, demo GIF, architecture and limitations`
- [ ] M12.5 `chore: release v1.0.0 with changelog`

---
name: model-release
description: Package and publish ToolSense models by merging the LoRA adapter, converting to GGUF (Q8_0 and Q4_K_M) in a Kaggle notebook, registering versions in the local MLflow registry, and publishing adapters and GGUF files to the Hugging Face Hub with honest model and dataset cards that credit Phi-4-mini (MIT), Glaive v2 and BFCL (Apache 2.0). Use this when the plan reaches GGUF conversion, the quantization study, the model registry or release, or the owner says "publish", "GGUF", "model card" or "registry".
---

# Model release

## Steps
1. Choose the release candidate by **dev** results (never test), and record why in docs/decisions.md.
2. In a Kaggle notebook (`kaggle-notebook` skill):
   - merge the adapter into the base model in fp16
   - convert it to GGUF with Unsloth's GGUF export, or llama.cpp's `convert_hf_to_gguf.py` as a fallback
   - quantize to **Q8_0** and **Q4_K_M**
   - push the files to a private Hub repo
3. **Quantization study (M8):** evaluate fp16, Q8_0 and Q4_K_M on the same 300-example dev subset, recording accuracy, latency per request on CPU and peak memory.
4. **Register in MLflow (M9):** create a model version pointing to the Hub repo and revision, with its metrics and config. Promote the best to "production", with the reason recorded in docs/decisions.md.
5. **Cards:**
   - **Model card** (`docs/model-card-template.md`): base model and MIT license notice, training data and augmentation, method (QLoRA settings, DPO settings), evaluation with confidence intervals and baselines, quantization results, intended use, limitations and credits.
   - **Dataset card** (`docs/dataset-card-template.md`) for the processed data: source and Apache 2.0 license, filtering, grouped splits and the augmentation report.
6. Show the owner the cards and repo names. Keep repos private until M12, then make them public only after the owner's final OK and a secret scan.

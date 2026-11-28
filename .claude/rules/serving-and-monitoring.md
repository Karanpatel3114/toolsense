---
paths:
  - "src/toolsense/serve/**"
  - "src/toolsense/monitor/**"
  - "app/**"
---
# Serving and monitoring rules

## Serving
- The served model is the final merged model as a **Q4_K_M GGUF**, run on CPU with llama-cpp-python, downloaded from the Hugging Face Hub at a pinned revision when the app starts.
- Generation is **constrained to the output JSON schema** (llama.cpp JSON schema or grammar), and every output is validated against the request's tools before it's returned: the name exists, and the arguments match the schema.
- FastAPI endpoints: `/health`, `/predict` (tools plus message in; calls or refusal, validation flags and timing out). Limit the request size, the number of tools and requests per minute (values in config).
- The Gradio demo calls the same service code. It offers sample business tool sets (orders, calendar, CRM), shows the produced call or refusal, the validation result and latency, credits the data and model, and shows a notice that it's a demo model.
- The demo is a Gradio app on a free ZeroGPU Space (free personal accounts may host up to 2; Docker and other SDK Spaces now need PRO, see D-018). It runs the Q4_K_M GGUF with llama.cpp on the Space's CPU, or the model on ZeroGPU if CPU is too slow. Never select paid hardware. The FastAPI service runs in Docker locally and in the CI gate.

## Monitoring (Langfuse + drift)
- Trace every `/predict` call to **Langfuse** (Hobby cloud tier, free, no card) through its OpenTelemetry-based Python SDK: latency, tool count, input length, whether the output was a refusal, valid JSON or a hallucinated name, and optional thumbs up or down.
- **Privacy:** mask user text before sending. Send lengths, counts and flags, never the full message. The demo shows a notice that anonymous technical metrics are recorded.
- **Drift monitor:** compare recent traces with training-data statistics (input length, tool count, refusal rate, invalid-JSON rate) using the Population Stability Index, with thresholds in config, shown on a "Monitoring" tab in the Gradio demo. It computes on demand; no paid schedulers.
- Langfuse keys live only in Space secrets and a local `.env`.

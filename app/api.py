"""ToolSense HTTP API (M7.2, M7.3). Returns tool calls; never executes them.

Run locally::

    uv run --extra serve uvicorn app.api:app --port 8000          # fake model
    TOOLSENSE_GGUF=models/toolsense-phi4mini-Q4_K_M.gguf uv run --extra serve uvicorn app.api:app

``TOOLSENSE_GGUF`` (a local file) or ``TOOLSENSE_GGUF_REPO`` (a Hub repo) selects the model
(needs llama-cpp-python); without either, the API uses the deterministic fake model, so it
can be tried and tested without downloads (``toolsense.serve.load_engine``).

    curl -s localhost:8000/predict -H 'Content-Type: application/json' \
      -d '{"tools": [{"name": "get_weather", "parameters": {"type": "object",
           "properties": {"city": {"type": "string"}}}}], "message": "Weather in Paris?"}'
"""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from toolsense.config import load_config
from toolsense.monitor import DriftMonitor, MonitorConfig, Observer
from toolsense.serve import (
    BadRequestError,
    CallRequest,
    CallResponse,
    RateLimiter,
    ServeConfig,
    ToolCaller,
    load_engine,
)
from toolsense.tracing import tracer_from_env

ROOT = Path(__file__).resolve().parents[1]


monitor = DriftMonitor.from_config(load_config(ROOT / "configs/monitor.yaml", MonitorConfig), ROOT)


def build_caller() -> ToolCaller:
    config = Path(os.environ.get("TOOLSENSE_CONFIG", ROOT / "configs" / "serve.yaml"))
    cfg = load_config(config, ServeConfig)
    engine = load_engine(cfg)
    tracer = tracer_from_env(engine.name)
    observers: list[Observer] = [monitor.add] + ([tracer] if tracer else [])
    return ToolCaller(engine, cfg, observers)


caller = build_caller()
limiter = RateLimiter(caller.cfg.requests_per_minute)
app = FastAPI(title="ToolSense", version="0.1.0", description=__doc__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": caller.engine.name}


@app.get("/monitor")
def drift() -> list[dict[str, object]]:
    """PSI of recent requests against the training data (computed now, on demand)."""
    return monitor.report()


@app.post("/predict")
def predict(request: CallRequest, http: Request) -> CallResponse:
    if not limiter.allow(http.client.host if http.client else "unknown"):
        raise HTTPException(status_code=429, detail="too many requests; try again in a minute")
    try:
        return caller.call(request)
    except BadRequestError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except (ValueError, RuntimeError) as e:  # the engine failed (e.g. context overflow)
        raise HTTPException(status_code=503, detail=f"the model failed: {e}"[:300]) from e

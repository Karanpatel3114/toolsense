"""ToolSense HTTP API (M7.2). Returns tool calls; never executes them.

Run locally::

    uv run --extra serve uvicorn app.api:app --port 8000          # fake model
    TOOLSENSE_GGUF=models/toolsense-phi4mini-Q4_K_M.gguf uv run --extra serve uvicorn app.api:app

``TOOLSENSE_GGUF`` points at a GGUF file (needs llama-cpp-python); without it the API
uses the deterministic fake model, so it can be tried and tested without downloads.
"""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from toolsense.config import load_config
from toolsense.serve import (
    BadRequestError,
    CallRequest,
    CallResponse,
    Engine,
    FakeEngine,
    LlamaEngine,
    ServeConfig,
    ToolCaller,
)

ROOT = Path(__file__).resolve().parents[1]


def build_caller() -> ToolCaller:
    cfg = load_config(
        Path(os.environ.get("TOOLSENSE_CONFIG", ROOT / "configs/serve.yaml")), ServeConfig
    )
    gguf = os.environ.get("TOOLSENSE_GGUF")
    engine: Engine = LlamaEngine(Path(gguf), cfg) if gguf else FakeEngine()
    return ToolCaller(engine, cfg)


caller = build_caller()
app = FastAPI(title="ToolSense", version="0.1.0", description=__doc__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": caller.engine.name}


@app.post("/v1/tool-calls")
def tool_calls(request: CallRequest) -> CallResponse:
    try:
        return caller.call(request)
    except BadRequestError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

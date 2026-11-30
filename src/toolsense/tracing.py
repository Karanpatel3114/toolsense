"""Langfuse tracing for answered requests (M11.1), over its OpenTelemetry-based SDK.

Optional: active only when ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are set (a
local ``.env`` or Space secrets; ``LANGFUSE_BASE_URL`` picks the region) and the ``monitor``
extra is installed. Privacy by construction: a trace carries only the
:class:`~toolsense.monitor.RequestRecord` (lengths, counts, flags, latency), never the
message, the tools or the answer, so there is nothing left to mask.
"""

import logging
import os
from dataclasses import asdict
from typing import Any

from toolsense.monitor import RequestRecord

logger = logging.getLogger(__name__)


class LangfuseTracer:
    """An observer that sends one generation per answered request."""

    def __init__(self, client: Any, model: str) -> None:
        self.client = client
        self.model = model

    def __call__(self, record: RequestRecord) -> None:
        data = asdict(record)
        observation = self.client.start_observation(
            name="predict",
            as_type="generation",
            model=self.model,
            input={"input_chars": data["input_chars"], "n_tools": data["n_tools"]},
            output={k: data[k] for k in ("refusal", "invalid_json", "hallucinated")},
            metadata={
                "latency_ms": round(data["latency_ms"], 1),
                "constrained": data["constrained"],
            },
        )
        observation.end()


def tracer_from_env(model: str) -> LangfuseTracer | None:
    """A tracer when Langfuse keys are configured, otherwise None (tracing off)."""
    keys = [os.environ.get(k, "") for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")]
    if not all(keys) or any("dummy" in k for k in keys):  # .env.example placeholders
        return None
    try:
        from langfuse import Langfuse
    except ImportError:
        logger.warning("Langfuse keys are set but the 'monitor' extra isn't installed")
        return None
    try:
        return LangfuseTracer(Langfuse(), model)
    except Exception:  # a bad key or host must not stop the app from starting
        logger.exception("Langfuse could not start; tracing is off")
        return None

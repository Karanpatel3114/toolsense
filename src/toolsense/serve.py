"""Serve tool calls from the GGUF model with schema-constrained output (M7.2).

The FastAPI service (``app/api.py``) and the Gradio demo (``app/app.py``) both call
:class:`ToolCaller`. The prompt is the same as in training and evaluation
(``toolsense.prompting``), and decoding is constrained by a JSON schema built from the
request's own tools, so the model can only produce a JSON array whose items name one of
those tools with arguments matching its schema (or ``[]``).

The model runs through llama-cpp-python, imported only when a GGUF path is given; without
one, :class:`FakeEngine` answers deterministically so the API and demo work in tests.
Tool calls are only returned, never executed.
"""

import json
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from jsonschema import Draft7Validator, SchemaError
from pydantic import BaseModel, ConfigDict, Field

from toolsense.config import StrictModel
from toolsense.monitor import Observer, RequestRecord
from toolsense.parsing import parse_output
from toolsense.prompting import ChatMessage, prompt_messages, tools_json
from toolsense.schema import Message, Tool, ToolCall


class ServeConfig(StrictModel):
    """configs/serve.yaml."""

    n_ctx: int = Field(gt=0)
    n_threads: int = Field(gt=0)
    max_new_tokens: int = Field(gt=0)
    max_calls: int = Field(gt=0)  # longest array the constrained output allows
    constrained: bool = True
    max_tools: int = Field(gt=0)
    max_message_chars: int = Field(gt=0)
    max_tools_json_chars: int = Field(gt=0)
    max_schema_bound: int = Field(gt=0)  # largest minItems/maxLength/... a tool may use
    requests_per_minute: int = Field(gt=0)  # per client, in the API
    gguf_filename: str
    gguf_revision: str | None = None  # pinned revision of the GGUF repo (set after export)


class BadRequestError(ValueError):
    """A request the service refuses before running the model (too large or malformed)."""


def check_request(request: "CallRequest", cfg: ServeConfig) -> None:
    """Refuse oversized or malformed requests, so one request can't exhaust the CPU."""
    if len(request.tools) > cfg.max_tools:
        raise BadRequestError(f"at most {cfg.max_tools} tools per request")
    if len(request.message) > cfg.max_message_chars:
        raise BadRequestError(f"the message is limited to {cfg.max_message_chars} characters")
    names = [t.name for t in request.tools]
    if len(set(names)) != len(names):
        raise BadRequestError("tool names must be unique")
    if len(tools_json(request.tools)) > cfg.max_tools_json_chars:
        raise BadRequestError(f"the tool list is limited to {cfg.max_tools_json_chars} characters")
    for tool in request.tools:
        try:
            Draft7Validator.check_schema(tool.parameters)  # the draft parsing uses
        except SchemaError as e:
            raise BadRequestError(f"tool {tool.name}: invalid JSON schema ({e.message})") from e
        if tool.parameters.get("type", "object") != "object":
            raise BadRequestError(f"tool {tool.name}: parameters must be a JSON object schema")
        if problem := grammar_problem(tool.parameters, cfg.max_schema_bound):
            raise BadRequestError(f"tool {tool.name}: {problem}")


# Schema features llama.cpp's grammar converter can't handle safely once the tool schema is
# nested inside the answer schema (references resolve against the wrapper, unanchored
# patterns assert, and large bounds expand into huge grammars).
UNSUPPORTED_KEYWORDS = frozenset({"$ref", "$defs", "definitions", "pattern", "patternProperties"})
BOUND_KEYWORDS = frozenset(
    {"minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties"}
)


def grammar_problem(schema: Any, max_bound: int) -> str | None:
    """Why a tool schema is unsafe for constrained decoding, or None if it's fine."""
    if isinstance(schema, list):
        return next((p for item in schema if (p := grammar_problem(item, max_bound))), None)
    if not isinstance(schema, dict):
        return None
    for key, value in schema.items():
        if key in UNSUPPORTED_KEYWORDS:
            return f"the schema keyword {key!r} isn't supported"
        if key in BOUND_KEYWORDS and isinstance(value, int) and value > max_bound:
            return f"{key} is limited to {max_bound}"
        if key in ("properties",) and isinstance(value, dict):
            value = list(value.values())  # property names are free text, not keywords
        if problem := grammar_problem(value, max_bound):
            return problem
    return None


class CallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tools: list[Tool]
    message: str = Field(min_length=1)


class CallResponse(BaseModel):
    calls: list[ToolCall]
    valid: bool  # valid JSON, known names and schema-valid arguments
    errors: list[str]
    raw: str
    latency_ms: float
    model: str
    constrained: bool


def output_schema(tools: Sequence[Tool], max_calls: int) -> dict[str, Any]:
    """JSON schema of a valid answer: an array of calls to these tools, or ``[]``."""
    items = [
        {
            "type": "object",
            "properties": {
                "name": {"const": t.name},
                "arguments": t.parameters or {"type": "object"},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for t in tools
    ]
    schema: dict[str, Any] = {"type": "array", "maxItems": max_calls}
    if items:
        schema["items"] = items[0] if len(items) == 1 else {"anyOf": items}
    else:
        schema["maxItems"] = 0
    return schema


class Engine(Protocol):
    name: str

    def complete(self, messages: list[ChatMessage], schema: dict[str, Any] | None) -> str: ...


class LlamaEngine:
    """A GGUF model through llama-cpp-python (CPU), greedy, with an optional JSON schema."""

    def __init__(self, gguf: Path, cfg: ServeConfig) -> None:
        from llama_cpp import Llama

        self.name = gguf.name
        self._max_tokens = cfg.max_new_tokens
        self._lock = threading.Lock()  # a Llama isn't thread-safe; the API and demo use threads
        # Typed as Any: llama-cpp-python's stubs only exist where it's installed (not in CI).
        self._llm: Any = Llama(
            model_path=str(gguf), n_ctx=cfg.n_ctx, n_threads=cfg.n_threads, verbose=False
        )

    def complete(self, messages: list[ChatMessage], schema: dict[str, Any] | None) -> str:
        kwargs: dict[str, Any] = {}
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        with self._lock:
            out = self._llm.create_chat_completion(
                messages=messages, temperature=0.0, max_tokens=self._max_tokens, **kwargs
            )
        return str(out["choices"][0]["message"]["content"] or "").strip()


class FakeEngine:
    """Stand-in model for tests and the demo without a GGUF file: calls the first tool whose
    name words (after the verb, e.g. ``weather`` in ``get_weather``) all appear in the
    message, with no arguments; otherwise answers ``[]``."""

    name = "fake"

    def complete(self, messages: list[ChatMessage], schema: dict[str, Any] | None) -> str:
        text = messages[-1]["content"].lower()
        tools = json.loads(messages[0]["content"].split("\n")[1])  # line 2 holds the tools
        for tool in tools:
            words = [w for w in re.split(r"[_\W]+", tool["name"].lower()) if len(w) > 2]
            if words and all(w in text for w in words[1:] or words):
                return json.dumps([{"name": tool["name"], "arguments": {}}])
        return "[]"


def load_engine(cfg: ServeConfig) -> Engine:
    """The model to serve, from the environment:

    - ``TOOLSENSE_GGUF``: a local GGUF file;
    - ``TOOLSENSE_GGUF_REPO``: a Hub repo id; ``gguf_filename`` is downloaded at
      ``gguf_revision`` when the app starts (the Space sets this variable);
    - neither: the deterministic :class:`FakeEngine`.
    """
    if path := os.environ.get("TOOLSENSE_GGUF"):
        return LlamaEngine(Path(path), cfg)
    if repo := os.environ.get("TOOLSENSE_GGUF_REPO"):
        from huggingface_hub import hf_hub_download

        file = hf_hub_download(repo, cfg.gguf_filename, revision=cfg.gguf_revision)
        return LlamaEngine(Path(file), cfg)
    return FakeEngine()


class RateLimiter:
    """At most ``per_minute`` requests per client in any 60-second window (in memory)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client: str, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else now
        hits = self._hits[client]
        while hits and t - hits[0] >= 60:
            hits.popleft()
        if len(self._hits) > 10_000:  # forget idle clients so the table can't grow forever
            for key in [k for k, v in self._hits.items() if not v and k != client]:
                del self._hits[key]
        if len(hits) >= self.per_minute:
            return False
        hits.append(t)
        return True


class ToolCaller:
    """One request in, validated tool calls out."""

    def __init__(
        self, engine: Engine, cfg: ServeConfig, observers: Sequence[Observer] = ()
    ) -> None:
        self.engine = engine
        self.cfg = cfg
        self.observers = list(observers)  # drift monitor, tracing: numbers and flags only

    def call(self, request: CallRequest) -> CallResponse:
        check_request(request, self.cfg)
        messages = prompt_messages(request.tools, [Message(role="user", content=request.message)])
        schema = output_schema(request.tools, self.cfg.max_calls) if self.cfg.constrained else None
        t0 = time.perf_counter()
        raw = self.engine.complete(messages, schema)
        latency_ms = (time.perf_counter() - t0) * 1000
        parsed = parse_output(raw, request.tools)
        errors = ([parsed.error] if parsed.error else []) + [
            f"unknown function: {n}" for n in parsed.unknown_names
        ]
        errors += parsed.schema_errors
        self._notify(
            RequestRecord(
                input_chars=len(request.message),
                n_tools=len(request.tools),
                refusal=parsed.valid_json and not parsed.calls,
                invalid_json=not parsed.valid_json,
                hallucinated=bool(parsed.unknown_names),
                latency_ms=latency_ms,
                constrained=self.cfg.constrained,
            )
        )
        return CallResponse(
            calls=parsed.calls if parsed.valid_json else [],
            valid=parsed.ok,
            errors=errors,
            raw=raw,
            latency_ms=round(latency_ms, 1),
            model=self.engine.name,
            constrained=self.cfg.constrained,
        )

    def _notify(self, record: RequestRecord) -> None:
        for observer in self.observers:
            try:
                observer(record)
            except Exception:  # monitoring must never break a request
                logging.getLogger(__name__).exception("observer failed")

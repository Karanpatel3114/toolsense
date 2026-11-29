import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from fastapi.testclient import TestClient

from toolsense.config import load_config
from toolsense.prompting import ChatMessage, target_text
from toolsense.schema import Example, Tool
from toolsense.serve import (
    BadRequestError,
    CallRequest,
    FakeEngine,
    RateLimiter,
    ServeConfig,
    ToolCaller,
    check_request,
    load_engine,
    output_schema,
)

ROOT = Path(__file__).parents[1]
CFG = load_config(ROOT / "configs" / "serve.yaml", ServeConfig)
WEATHER = Tool(
    name="get_weather",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)
QUOTE = Tool(name="get_random_quote")


def valid(answer: Any, tools: list[Tool], max_calls: int = 5) -> bool:
    try:
        jsonschema.validate(answer, output_schema(tools, max_calls))
    except jsonschema.ValidationError:
        return False
    return True


def test_schema_accepts_good_answers_and_rejects_bad_ones() -> None:
    tools = [WEATHER, QUOTE]
    assert valid([], tools)
    assert valid([{"name": "get_weather", "arguments": {"city": "Paris"}}], tools)
    assert valid([{"name": "get_random_quote", "arguments": {}}], tools)
    assert not valid([{"name": "get_wether", "arguments": {"city": "Paris"}}], tools)
    assert not valid([{"name": "get_weather", "arguments": {}}], tools)  # missing city
    assert not valid([{"name": "get_weather"}], tools)
    assert not valid([{"name": "get_weather", "arguments": {"city": "P"}, "x": 1}], tools)
    assert not valid([{"name": "get_random_quote", "arguments": {}}] * 2, tools, max_calls=1)


def test_schema_with_no_tools_allows_only_an_empty_array() -> None:
    assert valid([], [])
    assert not valid([{"name": "anything", "arguments": {}}], [])


def test_schema_accepts_every_golden_answer() -> None:
    for line in (ROOT / "ci" / "golden.jsonl").read_text().splitlines():
        ex = Example.model_validate_json(line)
        assert valid(json.loads(target_text(ex.target_calls)), ex.tools), ex.id


class Scripted:
    name = "scripted"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.schema: dict[str, Any] | None = None

    def complete(self, messages: list[ChatMessage], schema: dict[str, Any] | None) -> str:
        self.schema = schema
        return self.reply


def test_caller_returns_valid_calls_and_passes_the_schema() -> None:
    engine = Scripted('[{"name": "get_weather", "arguments": {"city": "Paris"}}]')
    out = ToolCaller(engine, CFG).call(CallRequest(tools=[WEATHER], message="Weather in Paris?"))
    assert out.valid and out.errors == [] and out.calls[0].arguments == {"city": "Paris"}
    assert engine.schema == output_schema([WEATHER], CFG.max_calls)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ("Sure! Which city?", "Expecting value"),
        ('[{"name": "get_wether", "arguments": {}}]', "unknown function: get_wether"),
        ('[{"name": "get_weather", "arguments": {}}]', "city"),
    ],
)
def test_caller_reports_invalid_answers(reply: str, error: str) -> None:
    out = ToolCaller(Scripted(reply), CFG).call(CallRequest(tools=[WEATHER], message="hi"))
    assert not out.valid
    assert any(error in e for e in out.errors)


def test_fake_engine_calls_a_matching_tool_or_refuses() -> None:
    caller = ToolCaller(FakeEngine(), CFG)
    hit = caller.call(CallRequest(tools=[QUOTE, WEATHER], message="What's the weather?"))
    assert [c.name for c in hit.calls] == ["get_weather"]
    miss = caller.call(CallRequest(tools=[WEATHER], message="Book me a flight"))
    assert miss.calls == [] and miss.valid


def test_api_health_and_tool_calls() -> None:
    from app.api import app

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok", "model": "fake"}
    body = {"tools": [WEATHER.model_dump()], "message": "Weather in Paris?"}
    reply = client.post("/predict", json=body).json()
    assert reply["calls"] == [{"name": "get_weather", "arguments": {}}]
    assert reply["valid"] is False  # the fake model leaves out the required city
    assert client.post("/predict", json={"tools": [], "message": ""}).status_code == 422


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"tools": [QUOTE] * 2}, "unique"),
        ({"tools": [Tool(name=f"t{i}") for i in range(21)]}, "at most 20 tools"),
        ({"message": "x" * 2001}, "2000 characters"),
        ({"tools": [Tool(name="big", description="d" * 13000)]}, "tool list is limited"),
        ({"tools": [Tool(name="bad", parameters={"type": "objekt"})]}, "invalid JSON schema"),
        ({"tools": [Tool(name="arr", parameters={"type": "array"})]}, "JSON object schema"),
        (
            {"tools": [Tool(name="ref", parameters={"type": "object", "$defs": {}})]},
            "'\\$defs' isn't supported",
        ),
        (
            {
                "tools": [
                    Tool(
                        name="pat",
                        parameters={"type": "object", "properties": {"x": {"pattern": "a+"}}},
                    )
                ]
            },
            "'pattern' isn't supported",
        ),
        (
            {
                "tools": [
                    Tool(
                        name="big",
                        parameters={
                            "type": "object",
                            "properties": {"x": {"type": "array", "minItems": 100000}},
                        },
                    )
                ]
            },
            "minItems is limited to 64",
        ),
    ],
)
def test_bad_requests_are_refused_before_the_model(change: dict[str, Any], error: str) -> None:
    engine = Scripted("[]")
    request = CallRequest(**{"tools": [WEATHER], "message": "hi", **change})
    with pytest.raises(BadRequestError, match=error):
        ToolCaller(engine, CFG).call(request)
    assert engine.schema is None  # the model never ran


def test_every_golden_request_passes_the_checks() -> None:
    for line in (ROOT / "ci" / "golden.jsonl").read_text().splitlines():
        ex = Example.model_validate_json(line)
        check_request(CallRequest(tools=ex.tools, message=ex.messages[0].content), CFG)


def test_api_refuses_bad_requests_with_422() -> None:
    from app.api import app

    body = {"tools": [QUOTE.model_dump()] * 2, "message": "quote please"}
    reply = TestClient(app).post("/predict", json=body)
    assert reply.status_code == 422 and "unique" in reply.json()["detail"]


def test_rate_limiter_allows_n_per_minute_per_client() -> None:
    limiter = RateLimiter(2)
    assert limiter.allow("a", 0) and limiter.allow("a", 1)
    assert not limiter.allow("a", 2)
    assert limiter.allow("b", 2)  # other clients are counted separately
    assert limiter.allow("a", 61)  # the first hit left the 60-second window


def test_load_engine_defaults_to_the_fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOOLSENSE_GGUF", raising=False)
    monkeypatch.delenv("TOOLSENSE_GGUF_REPO", raising=False)
    assert isinstance(load_engine(CFG), FakeEngine)


def test_property_names_that_look_like_keywords_are_allowed() -> None:
    tool = Tool(
        name="search",
        parameters={"type": "object", "properties": {"pattern": {"type": "string"}}},
    )
    check_request(CallRequest(tools=[tool], message="find files"), CFG)

import itertools
import json
import math
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from toolsense.config import load_config
from toolsense.monitor import (
    DriftMonitor,
    MonitorConfig,
    RequestRecord,
    build_reference,
    psi,
    quantile_edges,
    shares,
)
from toolsense.schema import Example, Message, Tool, ToolCall
from toolsense.serve import CallRequest, FakeEngine, ServeConfig, ToolCaller
from toolsense.tracing import LangfuseTracer, tracer_from_env

ROOT = Path(__file__).parents[1]
CFG = load_config(ROOT / "configs" / "monitor.yaml", MonitorConfig)
SERVE = load_config(ROOT / "configs" / "serve.yaml", ServeConfig)


def record(chars: int = 60, tools: int = 1, refusal: bool = False, **kw: Any) -> RequestRecord:
    base = {"invalid_json": False, "hallucinated": False, "latency_ms": 5.0, "constrained": True}
    return RequestRecord(input_chars=chars, n_tools=tools, refusal=refusal, **(base | kw))


def example(i: int, tools: int, call: bool) -> Example:
    return Example(
        id=f"e{i}",
        tools=[Tool(name=f"t{k}") for k in range(tools)],
        messages=[Message(role="user", content="x" * (40 + i % 100))],
        target_calls=[ToolCall(name="t0")] if call else [],
    )


def test_psi_is_zero_for_identical_shares_and_grows_with_shift() -> None:
    assert psi([0.5, 0.5], [0.5, 0.5], 1e-4) == 0
    assert 0 < psi([0.5, 0.5], [0.6, 0.4], 1e-4) < psi([0.5, 0.5], [0.9, 0.1], 1e-4)
    with pytest.raises(ValueError):
        psi([1.0], [0.5, 0.5], 1e-4)


@given(
    st.lists(st.floats(0.01, 1), min_size=2, max_size=8),
    st.lists(st.floats(0.01, 1), min_size=2, max_size=8),
)
def test_psi_is_never_negative(a: list[float], b: list[float]) -> None:
    n = min(len(a), len(b))
    e = [x / sum(a[:n]) for x in a[:n]]
    o = [x / sum(b[:n]) for x in b[:n]]
    assert psi(e, o, 1e-4) >= -1e-12


def test_quantile_edges_and_shares_cover_every_value() -> None:
    values = [float(v) for v in range(100)]
    edges = quantile_edges(values, 4)
    assert edges == [25.0, 50.0, 75.0]
    assert shares(values, edges) == [0.25, 0.25, 0.25, 0.25]
    assert quantile_edges([1.0] * 8 + [2.0] * 2, 10) == [2.0]  # duplicates collapse


def test_reference_has_training_shares() -> None:
    examples = [example(i, 1 + (i % 5 == 0), call=i % 4 != 0) for i in range(200)]
    ref = build_reference(examples, CFG)
    assert ref["examples"] == 200
    assert math.isclose(sum(ref["input_chars"]["expected"]), 1)
    assert ref["refusal"]["expected"] == [0.75, 0.25]
    assert ref["invalid_json"]["expected"][1] == CFG.reference_invalid_rate


def test_committed_reference_matches_the_config() -> None:
    ref = json.loads((ROOT / CFG.reference).read_text())
    for name in ("input_chars", "n_tools"):
        assert len(ref[name]["expected"]) == len(ref[name]["edges"]) + 1
    assert set(ref) >= {"refusal", "invalid_json", "examples"}


def test_monitor_waits_for_enough_requests_then_flags_drift() -> None:
    monitor = DriftMonitor.from_config(CFG, ROOT)
    for _ in range(CFG.min_samples - 1):
        monitor.add(record())
    assert all(r["psi"] is None and r["status"] == "not enough data" for r in monitor.report())
    for _ in range(CFG.window):  # long messages, many tools, all invalid: far from training
        monitor.add(record(chars=1900, tools=15, invalid_json=True))
    rows = {r["feature"]: r for r in monitor.report()}
    assert len(monitor.records) == CFG.window
    assert {rows[f]["status"] for f in ("input_chars", "n_tools", "invalid_json")} == {"drift"}
    assert rows["invalid_json"]["recent"] == "100.0%"


def test_monitor_is_stable_on_training_like_traffic() -> None:
    ref = json.loads((ROOT / CFG.reference).read_text())
    monitor = DriftMonitor(CFG, ref)
    edges = ref["input_chars"]["edges"]
    lengths = [edges[0] - 1] + [(a + b) / 2 for a, b in itertools.pairwise(edges)]
    lengths += [edges[-1] + 10]
    for i in range(400):  # each length bin and the training refusal rate, in proportion
        monitor.add(record(chars=int(lengths[i % 10]), tools=1 + (i % 5 == 0), refusal=i % 13 < 3))
    rows = {r["feature"]: r for r in monitor.report()}
    assert rows["input_chars"]["status"] == "stable"
    assert rows["refusal"]["status"] == "stable"


def test_caller_sends_numbers_and_flags_to_observers_never_text() -> None:
    seen: list[RequestRecord] = []
    caller = ToolCaller(FakeEngine(), SERVE, [seen.append])
    message = "my secret account is 12345, weather please"
    caller.call(CallRequest(tools=[Tool(name="get_weather")], message=message))
    (rec,) = seen
    assert rec.input_chars == len(message) and rec.n_tools == 1 and not rec.invalid_json
    assert "secret" not in json.dumps(rec.__dict__)


def test_a_failing_observer_never_breaks_a_request() -> None:
    def broken(_: RequestRecord) -> None:
        raise RuntimeError("monitor down")

    out = ToolCaller(FakeEngine(), SERVE, [broken]).call(
        CallRequest(tools=[Tool(name="get_weather")], message="weather?")
    )
    assert out.valid


class FakeObservation:
    def __init__(self, sink: list[dict[str, Any]], kwargs: dict[str, Any]) -> None:
        self.sink, self.kwargs = sink, kwargs

    def end(self) -> None:
        self.sink.append(self.kwargs)


class FakeLangfuse:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def start_observation(self, **kwargs: Any) -> FakeObservation:
        return FakeObservation(self.sent, kwargs)


def test_tracer_sends_one_generation_with_flags_only() -> None:
    client = FakeLangfuse()
    LangfuseTracer(client, "fake")(record(chars=77, hallucinated=True))
    (sent,) = client.sent
    assert sent["name"] == "predict" and sent["as_type"] == "generation"
    assert sent["input"] == {"input_chars": 77, "n_tools": 1}
    assert sent["output"]["hallucinated"] is True


def test_tracing_is_off_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert tracer_from_env("fake") is None
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-dummy")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-dummy")
    assert tracer_from_env("fake") is None  # the .env.example placeholders


def test_api_reports_drift() -> None:
    from fastapi.testclient import TestClient

    from app.api import app

    rows = TestClient(app).get("/monitor").json()
    assert {r["feature"] for r in rows} == {"input_chars", "n_tools", "refusal", "invalid_json"}

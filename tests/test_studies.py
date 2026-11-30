import json
from pathlib import Path
from typing import Any

from toolsense.config import load_config
from toolsense.gguf_eval import generate_gguf, peak_rss_mb
from toolsense.schema import Example, Message, Tool, ToolCall
from toolsense.serve import output_schema
from toolsense.studies import StudiesConfig, latency_stats, run_name

ROOT = Path(__file__).parents[1]
TOOL = Tool(name="get_weather", parameters={"type": "object", "properties": {"city": {}}})


def example(i: int) -> Example:
    return Example(
        id=f"e{i}",
        tools=[TOOL],
        messages=[Message(role="user", content=f"weather {i}")],
        target_calls=[ToolCall(name="get_weather", arguments={"city": "Paris"})],
    )


class FakeServer:
    def __init__(self, fail_on: str | None = None) -> None:
        self.schemas: list[dict[str, Any] | None] = []
        self.fail_on = fail_on

    def complete(
        self, prompt: str, max_new_tokens: int, schema: dict[str, Any] | None = None
    ) -> tuple[str, float]:
        if prompt == self.fail_on:
            raise TimeoutError("slow")
        self.schemas.append(schema)
        return json.dumps([{"name": "get_weather", "arguments": {"city": "Paris"}}]), 0.5


def test_config_loads_and_smoke_is_a_subset() -> None:
    cfg = load_config(ROOT / "configs" / "studies.yaml", StudiesConfig)
    assert set(cfg.smoke.quantizations) <= set(cfg.quantizations)
    assert "test" not in cfg.splits and "bfcl_full" not in cfg.splits  # M12 only


def test_generate_gguf_passes_schemas_only_when_constrained() -> None:
    exs = [example(i) for i in range(3)]
    free, constrained = FakeServer(), FakeServer()
    preds = generate_gguf(free, exs, lambda e: e.id, 64, False, 5)  # type: ignore[arg-type]
    generate_gguf(constrained, exs, lambda e: e.id, 64, True, 5, workers=2)  # type: ignore[arg-type]
    assert [p.id for p in preds] == ["e0", "e1", "e2"] and all(p.output for p in preds)
    assert free.schemas == [None] * 3
    assert constrained.schemas == [output_schema([TOOL], 5)] * 3


def test_a_failed_request_becomes_an_error_not_a_gap() -> None:
    preds = generate_gguf(
        FakeServer(fail_on="e1"), [example(0), example(1)], lambda e: e.id, 64, False, 5
    )  # type: ignore[arg-type]
    assert preds[1].error == "TimeoutError: slow" and preds[1].output == ""


def test_helpers() -> None:
    assert run_name("Q4_K_M", True) == "gguf_q4_k_m_constrained"
    assert latency_stats([1.0, 2.0, 3.0, 10.0]) == {"mean_s": 4.0, "p50_s": 3.0, "p90_s": 10.0}
    assert peak_rss_mb(10**9) is None  # no such process (and no /proc on a Mac)

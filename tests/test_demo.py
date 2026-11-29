import json
from pathlib import Path

from toolsense.config import load_config
from toolsense.demo import EXAMPLES, TOOL_SETS, answer, tools_text
from toolsense.serve import CallRequest, FakeEngine, ServeConfig, ToolCaller, check_request

CFG = load_config(Path(__file__).parents[1] / "configs" / "serve.yaml", ServeConfig)
CALLER = ToolCaller(FakeEngine(), CFG)


def test_every_tool_set_has_examples_and_passes_the_request_checks() -> None:
    assert set(EXAMPLES) == set(TOOL_SETS)
    for name, tools in TOOL_SETS.items():
        for text in EXAMPLES[name]:
            check_request(CallRequest(tools=tools, message=text), CFG)
        assert json.loads(tools_text(name))[0]["name"] == tools[0].name


def test_answer_describes_calls_refusals_and_bad_input() -> None:
    hit = answer(CALLER, tools_text("Orders"), "What's my order status?")
    assert "get_order_status" in hit.calls_json and hit.verdict.startswith("Invalid")
    miss = answer(CALLER, tools_text("Orders"), "What's the weather?")
    assert miss.calls_json == "[]" and miss.verdict.startswith("No call")
    bad = answer(CALLER, "not json", "hi")
    assert bad.verdict == "Request refused"

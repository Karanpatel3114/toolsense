from pathlib import Path

from toolsense.config import load_config
from toolsense.data.build import read_jsonl
from toolsense.gate import GateConfig, request_for, score_golden, to_markdown, verdict
from toolsense.prompting import ChatMessage, target_text
from toolsense.serve import ServeConfig, ToolCaller

ROOT = Path(__file__).parents[1]
CFG = load_config(ROOT / "ci" / "thresholds.yaml", GateConfig)
SERVE = load_config(ROOT / CFG.serve_config, ServeConfig)
GOLDEN = read_jsonl(ROOT / CFG.golden)


class Oracle:
    """Answers the gold call for every golden request, except the ones listed as wrong."""

    name = "oracle"

    def __init__(self, wrong: int = 0) -> None:
        self.answers = {request_for(e).message: target_text(e.target_calls) for e in GOLDEN}
        self.wrong = {request_for(e).message for e in GOLDEN[:wrong]}

    def complete(self, messages: list[ChatMessage], schema: object) -> str:
        message = messages[-1]["content"]
        return (
            '[{"name": "not_a_tool", "arguments": {}}]'
            if message in self.wrong
            else (self.answers[message])
        )


def test_gate_passes_a_model_that_answers_the_golden_set() -> None:
    result = verdict(score_golden(ToolCaller(Oracle(), SERVE), GOLDEN), CFG)
    assert result["examples"] == 50 and result["passed"] and result["missed"] == []


def test_gate_fails_on_hallucinated_names_and_low_exact_match() -> None:
    result = verdict(score_golden(ToolCaller(Oracle(wrong=10), SERVE), GOLDEN), CFG)
    assert not result["passed"]
    assert [ok for name, ok in result["checks"].items() if "hallucinated" in name] == [False]
    assert "FAILED" in to_markdown(result, "oracle")

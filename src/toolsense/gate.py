"""The CI evaluation gate (M11.4)::

    TOOLSENSE_GGUF_REPO=<owner>/toolsense-phi4mini-gguf \\
        uv run --no-sync python -m toolsense.gate --config ci/thresholds.yaml

Runs the 50-example golden set (``ci/golden.jsonl``, drawn from dev) through the same
service code as the API (``toolsense.serve.ToolCaller``, schema-constrained, the pinned
Q4_K_M GGUF) and scores it with the evaluation's metric code. It fails (exit code 1) if exact
match, valid JSON or hallucinated names cross the thresholds in the config, so a change to
prompting, parsing or serving that breaks tool calling can't merge.
"""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from toolsense.config import StrictModel, load_config
from toolsense.data.build import read_jsonl
from toolsense.metrics import ExampleScore, score_example
from toolsense.parsing import parse_output
from toolsense.schema import Example
from toolsense.serve import CallRequest, ServeConfig, ToolCaller, load_engine

logger = logging.getLogger(__name__)


class GateConfig(StrictModel):
    golden: Path
    serve_config: Path
    min_exact_match: float = Field(ge=0, le=1)
    min_valid_json: float = Field(ge=0, le=1)
    max_unknown_calls: int = Field(ge=0)


def request_for(example: Example) -> CallRequest:
    message = [m.content for m in example.messages if m.role == "user"][-1]
    return CallRequest(tools=example.tools, message=message)


def score_golden(caller: ToolCaller, examples: Sequence[Example]) -> list[ExampleScore]:
    scores = []
    for ex in examples:
        response = caller.call(request_for(ex))
        scores.append(score_example(ex, parse_output(response.raw, ex.tools)))
    return scores


def verdict(scores: Sequence[ExampleScore], cfg: GateConfig) -> dict[str, Any]:
    n = len(scores)
    if n == 0:
        raise ValueError("the golden set is empty")
    exact = sum(s.exact_match for s in scores) / n
    valid = sum(s.valid_json for s in scores) / n
    unknown = sum(s.unknown_calls for s in scores)
    checks = {
        f"exact match {exact:.1%} >= {cfg.min_exact_match:.0%}": exact >= cfg.min_exact_match,
        f"valid JSON {valid:.1%} >= {cfg.min_valid_json:.0%}": valid >= cfg.min_valid_json,
        f"hallucinated calls {unknown} <= {cfg.max_unknown_calls}": unknown
        <= cfg.max_unknown_calls,
    }
    failed = [s.id for s in scores if not s.exact_match]
    return {"examples": n, "checks": checks, "passed": all(checks.values()), "missed": failed}


def to_markdown(result: dict[str, Any], model: str) -> str:
    lines = [f"### Golden-set gate: {'passed' if result['passed'] else 'FAILED'}", ""]
    lines += [f"Model `{model}`, {result['examples']} examples, constrained decoding.", ""]
    lines += [f"- {'✅' if ok else '❌'} {name}" for name, ok in result["checks"].items()]
    if result["missed"]:
        lines += ["", "Not exact: " + ", ".join(result["missed"])]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ci/thresholds.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, GateConfig)
    serve = load_config(cfg.serve_config, ServeConfig).model_copy(update={"constrained": True})
    caller = ToolCaller(load_engine(serve), serve)
    result = verdict(score_golden(caller, read_jsonl(cfg.golden)), cfg)
    report = to_markdown(result, caller.engine.name)
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()

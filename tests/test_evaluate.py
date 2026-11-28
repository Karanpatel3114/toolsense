import json
from pathlib import Path
from typing import Any

import pytest

from toolsense import evaluate
from toolsense.bfcl import BfclItem
from toolsense.config import load_config
from toolsense.data.build import write_jsonl
from toolsense.evaluate import EvalConfig, Prediction, error_type, evaluate_run, latency_summary
from toolsense.parsing import parse_output
from toolsense.schema import Example, Message, Tool, ToolCall

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    Tool(
        name="get_order",
        parameters={"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    ),
    Tool(name="get_time"),
]
ORDER = [ToolCall(name="get_order", arguments={"id": "A1"})]


def ex(i: int, calls: list[ToolCall]) -> Example:
    return Example(
        id=f"d{i}", tools=TOOLS, messages=[Message(role="user", content="q")], target_calls=calls
    )


def cfg(tmp: Path) -> EvalConfig:
    base = load_config(ROOT / "configs" / "eval.yaml", EvalConfig)
    return base.model_copy(update={"splits_dir": tmp / "splits", "results_dir": tmp / "results"})


def write_run(tmp: Path, split: str, preds: list[dict[str, Any]]) -> Path:
    run = tmp / "run"
    run.mkdir(exist_ok=True)
    info = {
        "model": "fake",
        "model_revision": "r1",
        "split": split,
        "git_commit": "abcdef1234",
        "date": "2026-11-28",
    }
    (run / "run.json").write_text(json.dumps({**info, "hardware": "Kaggle T4"}))
    (run / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds))
    return run


@pytest.mark.parametrize(
    ("gold", "output", "label"),
    [
        (ORDER, '[{"name": "get_order", "arguments": {"id": "A1"}}]', "correct"),
        (ORDER, "sure!", "invalid_output"),
        (ORDER, '[{"name": "get_weather", "arguments": {}}]', "hallucinated_name"),
        (ORDER, "[]", "false_refusal"),
        ([], '[{"name": "get_time", "arguments": {}}]', "missed_refusal"),
        (ORDER, '[{"name": "get_time", "arguments": {}}]', "wrong_function"),
        (ORDER, '[{"name": "get_order", "arguments": {"id": "B2"}}]', "wrong_arguments"),
        ([], "[]", "correct"),
    ],
)
def test_error_types(gold: list[ToolCall], output: str, label: str) -> None:
    assert error_type(ex(0, gold), parse_output(output, TOOLS)) == label


def test_latency_summary() -> None:
    preds = [Prediction(id=str(i), latency_s=float(i)) for i in range(1, 11)]
    summary = latency_summary(preds)
    assert summary["mean_s"] == 5.5 and summary["p50_s"] == 5.5 and summary["p90_s"] == 10.0
    assert latency_summary([Prediction(id="x")]) == {}


def test_scores_split_with_missing_and_failed_predictions(tmp_path: Path) -> None:
    write_jsonl(
        tmp_path / "splits" / "dev.jsonl", [ex(0, ORDER), ex(1, []), ex(2, ORDER), ex(3, ORDER)]
    )
    run = write_run(
        tmp_path,
        "dev",
        [
            {
                "id": "d0",
                "output": '[{"name": "get_order", "arguments": {"id": "A1"}}]',
                "latency_s": 1.0,
            },
            {"id": "d1", "output": "[]", "latency_s": 2.0},
            {"id": "d2", "output": "", "error": "timeout"},
            # d3 has no prediction at all
        ],
    )
    out = evaluate_run(run, cfg(tmp_path))
    assert out.name == "2026-11-28-abcdef1-fake-dev"
    data = json.loads((out / "metrics.json").read_text())
    assert data["n"] == 4
    assert data["metrics"]["exact_match"]["value"] == pytest.approx(0.5)
    assert data["metrics"]["valid_json"]["value"] == pytest.approx(0.5)
    assert data["errors"] == {"correct": 2, "invalid_output": 2}
    assert data["latency"]["mean_s"] == pytest.approx(1.5)
    md = (out / "metrics.md").read_text()
    assert "| exact_match | 0.500 |" in md and "Kaggle T4" in md
    assert len((out / "scores.jsonl").read_text().splitlines()) == 4
    assert (out / "predictions.jsonl").is_file() and (out / "run.json").is_file()


def test_unknown_prediction_ids_are_rejected(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "splits" / "test.jsonl", [ex(0, ORDER)])
    run = write_run(tmp_path, "test", [{"id": "not-in-split", "output": "[]"}])
    with pytest.raises(ValueError, match="not in test"):
        evaluate_run(run, cfg(tmp_path))


def bfcl_item(i: int, category: str) -> BfclItem:
    func = {
        "name": "get_order",
        "parameters": {
            "type": "dict",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    }
    truth = [] if category == "irrelevance" else [{"get_order": {"id": ["A1"]}}]
    return BfclItem(
        category=category,  # type: ignore[arg-type]
        example=ex(i, [] if category == "irrelevance" else ORDER).model_copy(
            update={"id": f"b{i}"}
        ),
        ground_truth=truth,
        functions=[func],
    )


def test_scores_bfcl_per_category(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    items = [
        bfcl_item(0, "simple_python"),
        bfcl_item(1, "simple_python"),
        bfcl_item(2, "irrelevance"),
    ]
    monkeypatch.setattr(evaluate, "load_bfcl", lambda c, subset: items)
    good = '[{"name": "get_order", "arguments": {"id": "a1"}}]'  # BFCL strings are case-insensitive
    run = write_run(
        tmp_path,
        "bfcl_dev",
        [{"id": "b0", "output": good}, {"id": "b1", "output": "[]"}, {"id": "b2", "output": "[]"}],
    )
    data = json.loads((evaluate_run(run, cfg(tmp_path)) / "metrics.json").read_text())
    assert data["metrics"]["bfcl_simple_python"]["value"] == pytest.approx(0.5)
    assert data["metrics"]["bfcl_irrelevance"]["value"] == pytest.approx(1.0)
    assert data["metrics"]["bfcl_overall"]["value"] == pytest.approx(0.75)  # mean of categories
    assert data["metrics"]["bfcl_ast_mean"]["value"] == pytest.approx(0.5)  # irrelevance excluded
    assert data["metrics"]["bfcl_ast_mean"]["n"] == 2
    assert data["errors"]["correct"] == 2


def test_duplicate_prediction_ids_are_rejected(tmp_path: Path) -> None:
    from toolsense.evaluate import DuplicatePredictionError

    write_jsonl(tmp_path / "splits" / "dev.jsonl", [ex(0, ORDER)])
    run = write_run(tmp_path, "dev", [{"id": "d0", "output": "[]"}, {"id": "d0", "output": "[]"}])
    with pytest.raises(DuplicatePredictionError):
        evaluate_run(run, cfg(tmp_path))


def test_existing_results_folder_is_never_overwritten(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "splits" / "dev.jsonl", [ex(0, ORDER)])
    run = write_run(tmp_path, "dev", [{"id": "d0", "output": "[]"}])
    first = evaluate_run(run, cfg(tmp_path), ROOT / "configs" / "eval.yaml")
    assert (first / "eval_config.yaml").read_text() == (ROOT / "configs" / "eval.yaml").read_text()
    with pytest.raises(FileExistsError):
        evaluate_run(run, cfg(tmp_path))


def test_recorded_error_makes_a_valid_looking_output_invalid() -> None:
    from toolsense.evaluate import parse_prediction

    pred = Prediction(id="d0", output='[{"name": "get_time", "arguments": {}}]', error="OOM")
    assert not parse_prediction(pred, ex(0, ORDER)).valid_json


def test_run_info_requires_model_revision(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from toolsense.evaluate import RunInfo

    with pytest.raises(ValidationError):
        RunInfo.model_validate({"model": "m", "split": "dev", "git_commit": "a", "date": "d"})


def test_fenced_empty_answer_counts_on_irrelevance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(evaluate, "load_bfcl", lambda c, subset: [bfcl_item(2, "irrelevance")])
    run = write_run(tmp_path, "bfcl_dev", [{"id": "b2", "output": "```json\n[]\n```"}])
    data = json.loads((evaluate_run(run, cfg(tmp_path)) / "metrics.json").read_text())
    assert data["metrics"]["bfcl_irrelevance"]["value"] == 1.0
    assert "bfcl_ast_mean" not in data["metrics"]


def test_predictions_for_the_full_set_are_rejected_on_the_dev_subset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dev_items = [bfcl_item(0, "simple_python")]
    monkeypatch.setattr(evaluate, "load_bfcl", lambda c, subset: dev_items)
    run = write_run(
        tmp_path, "bfcl_dev", [{"id": "b0", "output": "[]"}, {"id": "b1", "output": "[]"}]
    )
    with pytest.raises(ValueError, match="not in bfcl_dev"):
        evaluate_run(run, cfg(tmp_path))


def test_scoring_refuses_a_changed_split_file(tmp_path: Path) -> None:
    from toolsense.evaluate import DataMismatchError

    write_jsonl(tmp_path / "splits" / "dev.jsonl", [ex(0, ORDER)])
    run = write_run(tmp_path, "dev", [{"id": "d0", "output": "[]"}])
    info = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps({**info, "data_sha256": "0" * 64}))
    with pytest.raises(DataMismatchError):
        evaluate_run(run, cfg(tmp_path))

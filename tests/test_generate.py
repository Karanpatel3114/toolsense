import json
from pathlib import Path

from toolsense.config import load_config
from toolsense.data.build import write_jsonl
from toolsense.eval_config import EvalConfig
from toolsense.evaluate import RunInfo, evaluate_run
from toolsense.generate import generate_predictions, write_run
from toolsense.prompting import target_text
from toolsense.schema import Example, Message, Tool, ToolCall

ROOT = Path(__file__).resolve().parents[1]


def ex(i: int) -> Example:
    return Example(
        id=f"g{i}",
        tools=[Tool(name="get_time")],
        messages=[Message(role="user", content=f"q{i}")],
        target_calls=[ToolCall(name="get_time")] if i % 2 else [],
    )


class FakeModel:
    """Returns scripted outputs: the gold answer for odd ids, chatter for even ones."""

    def __init__(self, examples: list[Example], fail_batches_over: int | None = None) -> None:
        self.answers = {e.messages[0].content: target_text(e.target_calls) for e in examples}
        self.fail_batches_over = fail_batches_over
        self.calls: list[int] = []

    def render(self, e: Example) -> str:
        return e.messages[0].content

    def generate(self, prompts: list[str]) -> list[str]:
        self.calls.append(len(prompts))
        if self.fail_batches_over is not None and len(prompts) > self.fail_batches_over:
            raise RuntimeError("CUDA out of memory")
        if "q4" in prompts:
            raise RuntimeError("crash on q4")
        return [self.answers[p] if int(p[1:]) % 2 else "Sure, here you go" for p in prompts]


def test_eval_config_has_models_and_generation() -> None:
    cfg = load_config(ROOT / "configs" / "eval.yaml", EvalConfig)
    assert {"phi4mini_base", "qwen3_8b"} <= set(cfg.models)
    assert cfg.models["qwen3_8b"].template_kwargs == {"enable_thinking": False}
    assert cfg.generation.smoke_examples == 20


def test_batches_and_records_failures_instead_of_dropping_them() -> None:
    data = [ex(i) for i in range(6)]
    model = FakeModel(data, fail_batches_over=None)
    preds = generate_predictions(data, model.render, model.generate, batch_size=4)
    assert [p.id for p in preds] == [e.id for e in data]
    by_id = {p.id: p for p in preds}
    assert by_id["g4"].error and "crash on q4" in by_id["g4"].error  # failed alone, recorded
    assert by_id["g1"].output == target_text(data[1].target_calls)
    assert by_id["g5"].latency_s is not None


def test_out_of_memory_batches_fall_back_to_single_examples() -> None:
    data = [ex(1), ex(3), ex(5)]
    model = FakeModel(data, fail_batches_over=1)
    preds = generate_predictions(data, model.render, model.generate, batch_size=3)
    assert all(p.error is None for p in preds)
    assert model.calls == [3, 1, 1, 1]


def test_generated_run_is_scored_by_evaluate(tmp_path: Path) -> None:
    data = [ex(i) for i in range(1, 8, 2)]  # odd ids: the fake model answers correctly
    write_jsonl(tmp_path / "splits" / "dev.jsonl", data)
    model = FakeModel(data)
    preds = generate_predictions(data, model.render, model.generate, batch_size=2)
    info = RunInfo.model_validate(
        {
            "model": "fake",
            "model_revision": "r",
            "split": "dev",
            "git_commit": "1234567",
            "date": "2026-11-28",
        }
    )
    run = write_run(tmp_path / "run", info, preds)
    base = load_config(ROOT / "configs" / "eval.yaml", EvalConfig)
    cfg = base.model_copy(
        update={"splits_dir": tmp_path / "splits", "results_dir": tmp_path / "res"}
    )
    out = evaluate_run(run, cfg)
    metrics = json.loads((out / "metrics.json").read_text())["metrics"]
    assert metrics["exact_match"]["value"] == 1.0


def test_model_loads_once_for_several_splits(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from toolsense import generate

    data = {"dev": [ex(1), ex(2)], "test": [ex(3)]}
    loads: list[str] = []
    model = FakeModel(data["dev"] + data["test"])

    def fake_loader(spec, gen):  # type: ignore[no-untyped-def]
        loads.append(spec.repo_id)
        return model.render, model.generate

    monkeypatch.setattr(generate, "load_generator", fake_loader)
    monkeypatch.setattr(generate, "load_examples", lambda split, cfg, cache: data[split])
    cfg = load_config(ROOT / "configs" / "eval.yaml", EvalConfig)
    dirs = generate.run_spec_splits(
        cfg,
        "phi4mini_base",
        cfg.models["phi4mini_base"],
        ["dev", "test"],
        smoke=False,
        git_commit="abc1234",
        hardware="test",
        out_root=tmp_path,
    )
    assert loads == ["microsoft/Phi-4-mini-instruct"]
    assert [d.name for d in dirs] == ["phi4mini_base-dev", "phi4mini_base-test"]
    info = json.loads((dirs[1] / "run.json").read_text())
    assert (
        info["split"] == "test" and info["model_revision"] == cfg.models["phi4mini_base"].revision
    )

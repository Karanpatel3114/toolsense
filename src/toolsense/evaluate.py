"""Score a folder of model predictions on our splits or BFCL (Mac, no model needed).

Usage: ``uv run python -m toolsense.evaluate --run eval/results/tmp/<run>``

A run folder, written by a Kaggle evaluation notebook, holds:
- ``run.json``: the model and revision, the split (``dev``, ``test``, ``bfcl_dev`` or
  ``bfcl_full``), the git commit, the date, and generation settings
- ``predictions.jsonl``: one ``{"id", "output", "latency_s", "error"}`` line per example

Every example in the split is scored; a missing prediction or a recorded error counts
as an invalid output, so crashes and timeouts are wrong answers, never skipped. Results
go to ``eval/results/<date>-<shorthash>-<model>-<split>/`` as ``metrics.json`` and
``metrics.md``, with the run info, the evaluation config, the raw predictions and the
per-example scores.
"""

import argparse
import json
import logging
import random
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from toolsense.bfcl import BfclItem, load_bfcl
from toolsense.bfcl_checker import BfclResult, check_bfcl
from toolsense.config import load_config
from toolsense.data.build import read_jsonl
from toolsense.data.load import sha256_of
from toolsense.eval_config import EvalConfig
from toolsense.metrics import (
    BootstrapConfig,
    ExampleScore,
    MetricValue,
    aggregate,
    calls_match,
    percentile_interval,
    score_example,
)
from toolsense.parsing import ParseResult, parse_output
from toolsense.schema import Example

logger = logging.getLogger(__name__)

SplitName = Literal["dev", "test", "bfcl_dev", "bfcl_full"]


class RunInfo(BaseModel):
    """Metadata written by the notebook; extra fields (settings, hardware) are kept."""

    model_config = ConfigDict(extra="allow")

    model: str
    model_revision: str
    split: SplitName
    git_commit: str
    date: str


class Prediction(BaseModel):
    id: str
    output: str = ""
    latency_s: float | None = None
    error: str | None = None


class DataMismatchError(ValueError):
    """The local split file differs from the one the run used (by SHA-256)."""


class DuplicatePredictionError(ValueError):
    """The same example id appears twice, e.g. after a resumed notebook run."""


def read_predictions(path: Path) -> dict[str, Prediction]:
    preds: dict[str, Prediction] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = Prediction.model_validate_json(line)
                if p.id in preds:
                    raise DuplicatePredictionError(f"{path}: id {p.id!r} appears more than once")
                preds[p.id] = p
    return preds


def parse_prediction(pred: Prediction | None, example: Example) -> ParseResult:
    """A missing prediction or a recorded error is an invalid output."""
    if pred is None or pred.error is not None:
        reason = "missing prediction" if pred is None else f"run error: {pred.error}"
        return ParseResult(raw="", valid_json=False, error=reason)
    return parse_output(pred.output, example.tools)


def error_type(gold: Example, parsed: ParseResult) -> str:
    """One label per example, for the error breakdown in metrics.md."""
    if not parsed.valid_json:
        return "invalid_output"
    if calls_match(parsed.calls, gold.target_calls):
        return "correct"
    if parsed.unknown_names:
        return "hallucinated_name"
    if gold.target_calls and not parsed.calls:
        return "false_refusal"
    if not gold.target_calls:
        return "missed_refusal"
    if sorted(c.name for c in parsed.calls) != sorted(c.name for c in gold.target_calls):
        return "wrong_function"
    return "wrong_arguments"


def latency_summary(preds: Sequence[Prediction]) -> dict[str, float]:
    values = sorted(p.latency_s for p in preds if p.latency_s is not None)
    if not values:
        return {}
    return {
        "mean_s": statistics.fmean(values),
        "p50_s": statistics.median(values),
        "p90_s": values[min(len(values) - 1, int(0.9 * len(values)))],
        "n": float(len(values)),
    }


# BFCL's "AST" summary averages these four categories; irrelevance is reported on its own.
AST_CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple")


def _accuracy_ci(
    groups: dict[str, list[bool]], summaries: dict[str, list[str]], cfg: BootstrapConfig
) -> tuple[dict[str, MetricValue], dict[str, MetricValue]]:
    """Per-group accuracy and unweighted means over sets of groups (stratified bootstrap)."""

    def acc(v: list[bool]) -> float:
        return sum(v) / len(v)

    rng = random.Random(cfg.seed)
    group_draws: dict[str, list[float]] = {g: [] for g in groups}
    summary_draws: dict[str, list[float]] = {name: [] for name in summaries}
    for _ in range(cfg.resamples):
        sample = {g: acc(rng.choices(v, k=len(v))) for g, v in groups.items()}
        for g, a in sample.items():
            group_draws[g].append(a)
        for name, members in summaries.items():
            summary_draws[name].append(statistics.fmean(sample[g] for g in members))

    def metric(draws: list[float], value: float, n: int) -> MetricValue:
        lo, hi = percentile_interval(draws, cfg.confidence)
        return MetricValue(value=value, low=lo, high=hi, n=n)

    per_group = {g: metric(group_draws[g], acc(v), len(v)) for g, v in groups.items()}
    means = {
        name: metric(
            summary_draws[name],
            statistics.fmean(acc(groups[g]) for g in members),
            sum(len(groups[g]) for g in members),
        )
        for name, members in summaries.items()
    }
    return per_group, means


def score_split(
    examples: Sequence[Example], preds: dict[str, Prediction], cfg: BootstrapConfig
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scores: list[ExampleScore] = []
    rows: list[dict[str, Any]] = []
    for ex in examples:
        parsed = parse_prediction(preds.get(ex.id), ex)
        score = score_example(ex, parsed)
        scores.append(score)
        rows.append({**score.model_dump(), "error_type": error_type(ex, parsed)})
    metrics = {k: v.model_dump() for k, v in aggregate(scores, cfg).items()}
    return {
        "metrics": metrics,
        "errors": dict(Counter(r["error_type"] for r in rows)),
        "n": len(examples),
    }, rows


def score_bfcl(
    items: Sequence[BfclItem], preds: dict[str, Prediction], cfg: BootstrapConfig
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results: list[BfclResult] = []
    scores: list[ExampleScore] = []
    for item in items:
        parsed = parse_prediction(preds.get(item.example.id), item.example)
        results.append(check_bfcl(item, parsed))
        scores.append(score_example(item.example, parsed))
    groups: dict[str, list[bool]] = {}
    for r in results:
        groups.setdefault(r.category, []).append(r.valid)
    summaries = {"bfcl_overall": sorted(groups)}
    ast = [c for c in AST_CATEGORIES if c in groups]
    if ast:
        summaries["bfcl_ast_mean"] = ast
    per_category, means = _accuracy_ci(groups, summaries, cfg)
    general = aggregate(scores, cfg)
    metrics = {f"bfcl_{c}": v.model_dump() for c, v in per_category.items()}
    metrics.update({name: m.model_dump() for name, m in means.items()})
    for name in ("valid_json", "hallucinated_name_rate"):
        if name in general:
            metrics[name] = general[name].model_dump()
    errors = Counter(r.error_type or "correct" for r in results)
    return {"metrics": metrics, "errors": dict(errors), "n": len(items)}, [
        r.model_dump() for r in results
    ]


def to_markdown(info: RunInfo, summary: dict[str, Any], latency: dict[str, float]) -> str:
    lines = [
        f"# {info.model} on {info.split}",
        "",
        f"- Date: {info.date}; commit: `{info.git_commit[:7]}`; examples: {summary['n']}",
        "",
        "| Metric | Value | 95% CI | n |",
        "|---|---|---|---|",
    ]
    for name, m in summary["metrics"].items():
        lines.append(
            f"| {name} | {m['value']:.3f} | {m['low']:.3f} to {m['high']:.3f} | {m['n']} |"
        )
    lines += ["", "| Outcome | Examples |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(summary["errors"].items())]
    if latency:
        hardware = getattr(info, "hardware", "not recorded")
        lines += [
            "",
            f"Latency per request: mean {latency['mean_s']:.2f} s, p50 {latency['p50_s']:.2f} s, "
            f"p90 {latency['p90_s']:.2f} s (hardware: {hardware}).",
        ]
    return "\n".join(lines) + "\n"


def evaluate_run(run_dir: Path, cfg: EvalConfig, config_path: Path | None = None) -> Path:
    """Score ``run_dir`` and write a new results folder; return its path.

    The folder is ``<date>-<shorthash>-<model>-<split>``; an existing folder is never
    overwritten, so two models scored on the same day and commit can't clobber each other.
    """
    info = RunInfo.model_validate_json((run_dir / "run.json").read_text())
    preds = read_predictions(run_dir / "predictions.jsonl")
    if info.split.startswith("bfcl"):
        recorded = getattr(info, "data_sha256", None)
        if recorded is not None and recorded != cfg.bfcl.wheel_sha256:
            raise DataMismatchError("the run used a different BFCL wheel than configs/eval.yaml")
        subset: Literal["dev", "full"] = "dev" if info.split == "bfcl_dev" else "full"
        items = load_bfcl(cfg.bfcl, subset)
        summary, rows = score_bfcl(items, preds, cfg.bootstrap)
        known = {i.example.id for i in items}
    else:
        split_file = cfg.splits_dir / f"{info.split}.jsonl"
        recorded = getattr(info, "data_sha256", None)
        if recorded is not None and recorded != sha256_of(split_file):
            raise DataMismatchError(
                f"{split_file} differs from the {info.split} file the run used on Kaggle; "
                "rebuild or download the pinned dataset revision before scoring"
            )
        examples = read_jsonl(split_file)
        summary, rows = score_split(examples, preds, cfg.bootstrap)
        known = {e.id for e in examples}
    unknown = set(preds) - known
    if unknown:
        raise ValueError(f"{len(unknown)} predictions have ids not in {info.split}")
    summary["latency"] = latency_summary(list(preds.values()))
    summary["run"] = info.model_dump()

    out = cfg.results_dir / f"{info.date}-{info.git_commit[:7]}-{info.model}-{info.split}"
    out.mkdir(parents=True, exist_ok=False)
    if config_path is not None:
        (out / "eval_config.yaml").write_text(config_path.read_text())
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "metrics.md").write_text(to_markdown(info, summary, summary["latency"]))
    (out / "run.json").write_text(json.dumps(info.model_dump(), indent=2) + "\n")
    (out / "predictions.jsonl").write_text((run_dir / "predictions.jsonl").read_text())
    with (out / "scores.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    logger.info("wrote %s", out)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="folder with run.json")
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = evaluate_run(args.run, load_config(args.config, EvalConfig), args.config)
    logger.info("\n%s", (out / "metrics.md").read_text())


if __name__ == "__main__":
    main()

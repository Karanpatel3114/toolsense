"""A local MLflow model registry for ToolSense's model versions (M9.2, on the Mac)::

    uv run --extra registry python -m toolsense.registry --config configs/registry.yaml

Weights stay on the Hugging Face Hub. Each registry version points at a private Hub repo
and revision and carries the scores from its committed results folders, so "which model is
in production, and why" has one answer. The best version on the configured metric gets the
``production`` alias. The registry lives in ``mlflow.db`` (gitignored) and can be rebuilt
from the config at any time.
"""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from toolsense.config import StrictModel, load_config

logger = logging.getLogger(__name__)


class VersionEntry(StrictModel):
    label: str  # e.g. sft_plain
    hub_repo: str  # repo name under the owner's account (no username in the repo)
    revision: str = Field(min_length=7)
    description: str
    results: dict[str, Path]  # split -> committed results folder with metrics.json
    candidate: bool = True  # False: registered for comparison only (e.g. a study run)


class RegistryConfig(StrictModel):
    model_name: str
    tracking_uri: str  # sqlite:///mlflow.db (local)
    promote_metric: str  # e.g. dev.exact_match
    tie_break_metric: str  # e.g. bfcl_dev.bfcl_ast_mean
    tie_margin: float = Field(ge=0)  # promote-metric differences this small count as a tie
    versions: list[VersionEntry]


def load_scores(entry: VersionEntry, root: Path) -> dict[str, float]:
    """Headline metrics as ``<split>.<metric>`` from each results folder's metrics.json."""
    scores: dict[str, float] = {}
    for split, folder in entry.results.items():
        metrics = json.loads((root / folder / "metrics.json").read_text())["metrics"]
        for name, value in metrics.items():
            if isinstance(value, dict) and isinstance(value.get("value"), int | float):
                scores[f"{split}.{name}"] = float(value["value"])
    return scores


def best_version(
    scored: dict[str, dict[str, float]], metric: str, tie_break: str, tie_margin: float = 0.0
) -> str:
    """The best label on ``metric``; versions within ``tie_margin`` of the top are a tie,
    settled by ``tie_break`` (dev differences inside the noise shouldn't pick the model)."""
    eligible = {label: s for label, s in scored.items() if metric in s}
    if not eligible:
        raise ValueError(f"no version has {metric}")
    top = max(s[metric] for s in eligible.values())
    tied = {label: s for label, s in eligible.items() if top - s[metric] <= tie_margin}
    # A full tie keeps the earliest-listed version (max returns the first maximum), so a new
    # version must beat the incumbent to replace it.
    return max(tied, key=lambda label: (tied[label].get(tie_break, 0.0), tied[label][metric]))


def build(cfg: RegistryConfig, root: Path) -> dict[str, Any]:
    """Register every version with its scores and set the production alias; return a summary."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(cfg.tracking_uri)
    client = MlflowClient()
    if client.search_registered_models(filter_string=f"name = '{cfg.model_name}'"):
        client.delete_registered_model(cfg.model_name)  # rebuilt from the config each time
    client.create_registered_model(cfg.model_name, description="ToolSense tool-calling adapters")
    experiment = mlflow.set_experiment(f"{cfg.model_name}-registry")
    scored: dict[str, dict[str, float]] = {}
    versions: dict[str, str] = {}
    for entry in cfg.versions:
        scores = load_scores(entry, root)
        scored[entry.label] = scores
        with mlflow.start_run(run_name=entry.label, experiment_id=experiment.experiment_id) as run:
            mlflow.log_params(
                {"label": entry.label, "hub_repo": entry.hub_repo, "revision": entry.revision}
            )
            mlflow.log_metrics({k.replace(".", "/"): v for k, v in scores.items()})
            mlflow.set_tags(
                {
                    "description": entry.description,
                    **{f"results.{s}": str(p) for s, p in entry.results.items()},
                }
            )
        version = client.create_model_version(
            cfg.model_name,
            source=f"hf://{entry.hub_repo}@{entry.revision}",
            run_id=run.info.run_id,
            description=entry.description,
            tags={"label": entry.label},
        )
        versions[entry.label] = str(version.version)
    candidates = {e.label: scored[e.label] for e in cfg.versions if e.candidate}
    best = best_version(candidates, cfg.promote_metric, cfg.tie_break_metric, cfg.tie_margin)
    client.set_registered_model_alias(cfg.model_name, "production", versions[best])
    return {
        "model": cfg.model_name,
        "versions": versions,
        "production": best,
        "promote_metric": cfg.promote_metric,
        "scores": scored,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/registry.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(args.config, RegistryConfig)
    summary = build(cfg, Path.cwd())
    print(f"production: {summary['production']} (by {summary['promote_metric']})")
    for label, number in summary["versions"].items():
        s = summary["scores"][label]
        print(
            f"  v{number} {label}: "
            + ", ".join(
                f"{k} {s[k]:.3f}" for k in (cfg.promote_metric, cfg.tie_break_metric) if k in s
            )
        )


if __name__ == "__main__":
    main()

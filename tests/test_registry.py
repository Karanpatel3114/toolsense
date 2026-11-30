import json
from pathlib import Path

import pytest

from toolsense.config import load_config
from toolsense.registry import RegistryConfig, VersionEntry, best_version, build, load_scores

ROOT = Path(__file__).parents[1]


def _results(root: Path, name: str, exact: float, ast: float) -> dict[str, Path]:
    for split, metric, value in (("dev", "exact_match", exact), ("bfcl_dev", "bfcl_ast_mean", ast)):
        folder = root / f"{name}-{split}"
        folder.mkdir(parents=True)
        metrics = {"metrics": {metric: {"value": value, "low": 0, "high": 1, "n": 10}}}
        (folder / "metrics.json").write_text(json.dumps(metrics))
    return {"dev": Path(f"{name}-dev"), "bfcl_dev": Path(f"{name}-bfcl_dev")}


def test_best_version_uses_the_metric_then_the_tie_break() -> None:
    scored = {"a": {"m": 0.905, "t": 0.5}, "b": {"m": 0.900, "t": 0.7}, "c": {"t": 1.0}}
    assert best_version(scored, "m", "t") == "a"  # strict: the higher metric wins
    assert best_version(scored, "m", "t", tie_margin=0.01) == "b"  # a tie: BFCL decides
    with pytest.raises(ValueError):
        best_version({"c": {"t": 1.0}}, "m", "t")


def test_config_points_at_committed_results() -> None:
    cfg = load_config(ROOT / "configs" / "registry.yaml", RegistryConfig)
    for entry in cfg.versions:
        scores = load_scores(entry, ROOT)
        assert cfg.promote_metric in scores, entry.label


def test_build_registers_versions_and_promotes_the_best(tmp_path: Path) -> None:
    cfg = RegistryConfig(
        model_name="toolsense-test",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        promote_metric="dev.exact_match",
        tie_break_metric="bfcl_dev.bfcl_ast_mean",
        tie_margin=0.01,
        versions=[
            VersionEntry(
                label=n,
                hub_repo=f"repo-{n}",
                revision="abcdef1",
                description=n,
                results=_results(tmp_path, n, exact, 0.5),
            )
            for n, exact in (("low", 0.6), ("high", 0.9))
        ],
    )
    summary = build(cfg, tmp_path)
    assert summary["production"] == "high" and summary["versions"] == {"low": "1", "high": "2"}
    again = build(cfg, tmp_path)  # rebuilding from the config gives the same registry
    assert again["versions"] == {"low": "1", "high": "2"}

    from mlflow import MlflowClient

    version = MlflowClient(tracking_uri=cfg.tracking_uri).get_model_version_by_alias(
        "toolsense-test", "production"
    )
    assert version.source == "hf://repo-high@abcdef1"


def test_study_runs_are_registered_but_never_promoted(tmp_path: Path) -> None:
    def entry(n: str, exact: float, candidate: bool) -> VersionEntry:
        return VersionEntry(
            label=n,
            hub_repo=f"repo-{n}",
            revision="abcdef1",
            description=n,
            results=_results(tmp_path, n, exact, 0.5),
            candidate=candidate,
        )

    cfg = RegistryConfig(
        model_name="toolsense-test",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        promote_metric="dev.exact_match",
        tie_break_metric="bfcl_dev.bfcl_ast_mean",
        tie_margin=0.01,
        versions=[entry("shipped", 0.8, True), entry("study", 0.95, False)],
    )
    summary = build(cfg, tmp_path)
    assert summary["production"] == "shipped" and set(summary["versions"]) == {"shipped", "study"}


def test_a_full_tie_keeps_the_earliest_listed_version() -> None:
    same = {"dev.exact_match": 0.9, "bfcl_dev.bfcl_ast_mean": 0.7}
    scored = {"incumbent": dict(same), "challenger": dict(same)}
    assert best_version(scored, "dev.exact_match", "bfcl_dev.bfcl_ast_mean", 0.01) == "incumbent"

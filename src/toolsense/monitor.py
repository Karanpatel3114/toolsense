"""Drift monitoring for the served model (M11.2)::

    uv run python -m toolsense.monitor --config configs/monitor.yaml   # build the reference

Each answered request becomes a :class:`RequestRecord` of lengths, counts and flags only,
never the user's text. :class:`DriftMonitor` keeps the most recent records in memory and,
on demand, compares them with the training data using the Population Stability Index (PSI):
input length, tool count and predicted refusals against the training set (gold refusal rate
as the proxy), invalid-JSON rate against the served model's dev evaluation. Only
schema-constrained requests (what the API serves) belong in it. Bin edges and expected
shares come from ``configs/drift_reference.json``, built once from the private training set
(aggregates only).
"""

import argparse
import json
import logging
import math
import threading
from bisect import bisect_right
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field

from toolsense.config import StrictModel, load_config
from toolsense.data.build import read_jsonl
from toolsense.hub import HubFile
from toolsense.schema import Example, Tool

logger = logging.getLogger(__name__)

NUMERIC = ("input_chars", "n_tools")
FLAGS = ("refusal", "invalid_json")


class MonitorConfig(StrictModel):
    reference: Path  # bin edges and expected shares (JSON, aggregates only)
    train_data: HubFile  # source of the reference (private; read on the Mac)
    bins: int = Field(ge=2)  # quantile bins for numeric features
    reference_invalid_rate: float = Field(ge=0, le=1)  # served model's dev invalid-JSON rate
    window: int = Field(gt=0)  # recent requests kept in memory
    min_samples: int = Field(gt=0)  # below this, PSI is too noisy to report
    epsilon: float = Field(gt=0)  # floor for empty bins (PSI takes a log)
    psi_moderate: float = Field(gt=0)
    psi_drift: float = Field(gt=0)


@dataclass(frozen=True)
class RequestRecord:
    """One answered request, as numbers and flags only (nothing the user typed)."""

    input_chars: int
    n_tools: int
    refusal: bool  # valid answer with no call
    invalid_json: bool
    hallucinated: bool  # a call to a name not in the tool list
    latency_ms: float
    constrained: bool

    def value(self, feature: str) -> float:
        return float(getattr(self, feature))


Observer = Callable[[RequestRecord], None]  # receives every answered request


def request_features(tools: Sequence[Tool], message: str) -> tuple[int, int]:
    return len(message), len(tools)


def example_features(example: Example) -> tuple[int, int]:
    message = " ".join(m.content for m in example.messages if m.role == "user")
    return request_features(example.tools, message)


def quantile_edges(values: Sequence[float], bins: int) -> list[float]:
    """Interior bin edges at the training quantiles, duplicates removed (tool counts are
    small integers, so several quantiles can coincide)."""
    ordered = sorted(values)
    cuts = {ordered[min(len(ordered) - 1, (len(ordered) * k) // bins)] for k in range(1, bins)}
    return sorted(cuts - {ordered[0]})


def shares(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Share of values in each bin: (-inf, e0), [e0, e1), ..., [e_last, inf)."""
    counts = [0] * (len(edges) + 1)
    for v in values:
        counts[bisect_right(edges, v)] += 1
    total = max(1, len(values))
    return [c / total for c in counts]


def psi(expected: Sequence[float], actual: Sequence[float], epsilon: float) -> float:
    """Population Stability Index: sum of (a - e) * ln(a / e), with empty bins floored."""
    if len(expected) != len(actual):
        raise ValueError("expected and actual need the same bins")
    total = 0.0
    for e, a in zip(expected, actual, strict=True):
        e, a = max(e, epsilon), max(a, epsilon)
        total += (a - e) * math.log(a / e)
    return total


def build_reference(examples: Sequence[Example], cfg: MonitorConfig) -> dict[str, Any]:
    feats = [example_features(e) for e in examples]
    reference: dict[str, Any] = {"examples": len(examples)}
    for i, name in enumerate(NUMERIC):
        values = [float(f[i]) for f in feats]
        edges = quantile_edges(values, cfg.bins)
        reference[name] = {"edges": edges, "expected": shares(values, edges)}
    refusal = sum(not e.target_calls for e in examples) / max(1, len(examples))
    reference["refusal"] = {"expected": [1 - refusal, refusal]}
    reference["invalid_json"] = {
        "expected": [1 - cfg.reference_invalid_rate, cfg.reference_invalid_rate]
    }
    return reference


def status(value: float | None, cfg: MonitorConfig) -> str:
    if value is None:
        return "not enough data"
    if value >= cfg.psi_drift:
        return "drift"
    return "moderate" if value >= cfg.psi_moderate else "stable"


class DriftMonitor:
    """Recent requests in memory; PSI against the reference on demand."""

    def __init__(self, cfg: MonitorConfig, reference: dict[str, Any]) -> None:
        self.cfg = cfg
        self.reference = reference
        self.records: deque[RequestRecord] = deque(maxlen=cfg.window)
        self._lock = threading.Lock()  # requests arrive on several threads

    @classmethod
    def from_config(cls, cfg: MonitorConfig, root: Path) -> "DriftMonitor":
        return cls(cfg, json.loads((root / cfg.reference).read_text()))

    def add(self, record: RequestRecord) -> None:
        with self._lock:
            self.records.append(record)

    def report(self) -> list[dict[str, Any]]:
        """One row per feature: PSI, status, and the recent vs training summary."""
        with self._lock:
            recent = list(self.records)
        enough = len(recent) >= self.cfg.min_samples
        rows = []
        for name in NUMERIC + FLAGS:
            ref = self.reference[name]
            values = [r.value(name) for r in recent]
            if name in NUMERIC:
                actual = shares(values, ref["edges"])
                summary = f"median {_median(values):.0f}" if values else "-"
            else:
                rate = sum(values) / len(values) if values else 0.0
                actual = [1 - rate, rate]
                summary = f"{rate:.1%}" if values else "-"
            value = psi(ref["expected"], actual, self.cfg.epsilon) if enough else None
            rows.append(
                {
                    "feature": name,
                    "psi": None if value is None else round(value, 3),
                    "status": status(value, self.cfg),
                    "recent": summary,
                    "n": len(recent),
                }
            )
        return rows


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def main(argv: Sequence[str] | None = None) -> None:
    from toolsense.hub import fetch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/monitor.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = load_config(args.config, MonitorConfig)
    examples = read_jsonl(fetch(cfg.train_data, Path("data/raw/hub")))  # gitignored cache
    reference = build_reference(examples, cfg)
    cfg.reference.write_text(json.dumps(reference, indent=2) + "\n")
    logger.info("wrote %s from %d training examples", cfg.reference, len(examples))


if __name__ == "__main__":
    main()

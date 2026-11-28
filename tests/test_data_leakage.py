"""Split-leakage and end-to-end build tests for the data pipeline."""

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from toolsense.data import build
from toolsense.data.build import read_jsonl
from toolsense.data.load import read_raw
from toolsense.data.split import SPLITS, assign_tools, example_tool_keys, split_examples
from toolsense.schema import Example, Message, Tool

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "glaive_sample.json"
PROCESSED = ROOT / "data" / "processed"

tool_names = st.sampled_from([f"tool_{i}" for i in range(30)] + ["Tool_1", " tool_2 "])
tool_sets = st.lists(tool_names, min_size=1, max_size=3, unique=True)


def make(i: int, names: list[str]) -> Example:
    return Example(
        id=f"e{i}",
        tools=[Tool(name=n) for n in names],
        messages=[Message(role="user", content="x")],
        target_calls=[],
    )


@settings(max_examples=60, deadline=None)
@given(
    sets=st.lists(tool_sets, min_size=1, max_size=120),
    seed=st.integers(0, 10_000),
    cap=st.integers(1, 50),
)
def test_no_tool_leaks_across_splits_for_any_layout(
    sets: list[list[str]], seed: int, cap: int
) -> None:
    data = [make(i, names) for i, names in enumerate(sets)]
    assignment = assign_tools(data, 0.1, 0.1, seed, cap)
    splits, report = split_examples(data, assignment, seed)
    owners: dict[str, str] = {}
    for split, examples in splits.items():
        for e in examples:
            for key in example_tool_keys(e):
                assert owners.setdefault(key, split) == split
    assert sum(map(len, splits.values())) + report.cross_split == len(data)


def test_build_main_writes_leak_free_splits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_text = (ROOT / "configs" / "data.yaml").read_text()
    cfg_text = cfg_text.replace("processed_dir: data/processed", f"processed_dir: {tmp_path}")
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(cfg_text)
    monkeypatch.setattr(build, "load_raw", lambda source, raw_dir: read_raw(FIXTURE))
    monkeypatch.setattr(build, "load_token_counter", lambda cfg, d: lambda s: len(s.split()))

    build.main(["--config", str(cfg_path)])

    for name in ("filtered.jsonl", "filter_report.md", "split_report.md", "split_assignment.json"):
        assert (tmp_path / name).is_file()
    filtered_ids = {e.id for e in read_jsonl(tmp_path / "filtered.jsonl")}
    split_ids = [e.id for s in SPLITS for e in read_jsonl(tmp_path / f"{s}.jsonl")]
    assert len(split_ids) == len(set(split_ids))
    assert set(split_ids) <= filtered_ids
    assignment = json.loads((tmp_path / "split_assignment.json").read_text())
    for s in SPLITS:
        for e in read_jsonl(tmp_path / f"{s}.jsonl"):
            assert all(assignment[k] == s for k in example_tool_keys(e))


@pytest.mark.skipif(
    not (PROCESSED / "test.jsonl").is_file(), reason="processed data not built on this machine"
)
def test_real_processed_splits_share_no_tools_or_examples() -> None:
    splits = {s: read_jsonl(PROCESSED / f"{s}.jsonl") for s in SPLITS}
    tools = {s: {k for e in ex for k in example_tool_keys(e)} for s, ex in splits.items()}
    assert not tools["train"] & tools["dev"]
    assert not tools["train"] & tools["test"]
    assert not tools["dev"] & tools["test"]
    ids = [e.id for ex in splits.values() for e in ex]
    assert len(ids) == len(set(ids))
    prompts = {s: {e.messages[0].content for e in ex} for s, ex in splits.items()}
    overlap = len(prompts["train"] & prompts["test"]) / max(1, len(prompts["test"]))
    assert overlap < 0.01, f"{overlap:.1%} of test prompts also appear in train"


def independent_key(name: str) -> str:
    """A second, separately written normalization: letters and digits only, no plural s."""
    import re

    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return key[:-1] if len(key) > 3 and key.endswith("s") and not key.endswith("ss") else key


@pytest.mark.skipif(
    not (PROCESSED / "test.jsonl").is_file(), reason="processed data not built on this machine"
)
def test_real_splits_share_no_tools_under_an_independent_normalization() -> None:
    names = {
        s: {independent_key(t.name) for e in read_jsonl(PROCESSED / f"{s}.jsonl") for t in e.tools}
        for s in SPLITS
    }
    assert not names["train"] & names["dev"]
    assert not names["train"] & names["test"]
    assert not names["dev"] & names["test"]
    dev_prompts = {e.messages[0].content.lower() for e in read_jsonl(PROCESSED / "dev.jsonl")}
    test_prompts = {e.messages[0].content.lower() for e in read_jsonl(PROCESSED / "test.jsonl")}
    assert not dev_prompts & test_prompts

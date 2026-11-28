from pathlib import Path

import pytest

from toolsense.config import read_yaml
from toolsense.data.build import read_jsonl
from toolsense.data.filter import content_problem
from toolsense.golden import KINDS, GoldenConfig, build_golden
from toolsense.schema import Example, Message, Tool, ToolCall

ROOT = Path(__file__).resolve().parents[1]
RAW = read_yaml(ROOT / "configs" / "eval.yaml")
CFG = GoldenConfig.model_validate(RAW["golden"])
GOLDEN = ROOT / CFG.output
DEV = ROOT / RAW["splits_dir"] / "dev.jsonl"


def ex(i: int, tools: int, call: bool) -> Example:
    names = [f"t{i}_{k}" for k in range(tools)]
    return Example(
        id=f"e{i:03d}",
        tools=[Tool(name=n) for n in names],
        messages=[Message(role="user", content=f"q{i}")],
        target_calls=[ToolCall(name=names[0])] if call else [],
    )


def small_cfg() -> GoldenConfig:
    return GoldenConfig(seed=1, single_call=3, call_with_distractor=2, refusal=2, output=Path("x"))


def test_build_golden_picks_each_kind_deterministically() -> None:
    dev = [ex(i, 1, True) for i in range(10)] + [ex(10 + i, 2, True) for i in range(4)]
    dev += [ex(20 + i, 1, False) for i in range(5)]
    golden = build_golden(dev, small_cfg())
    assert len(golden) == 7
    assert golden == build_golden(list(reversed(dev)), small_cfg())
    counts = {k: sum(f(e) for e in golden) for k, f in KINDS.items()}
    assert counts == {"single_call": 3, "call_with_distractor": 2, "refusal": 2}


def test_build_golden_fails_when_dev_is_too_small() -> None:
    with pytest.raises(ValueError, match="refusal"):
        build_golden([ex(i, 1, True) for i in range(5)] + [ex(9, 2, True)] * 2, small_cfg())


def test_committed_golden_set_is_valid() -> None:
    golden = read_jsonl(GOLDEN)
    assert len(golden) == CFG.single_call + CFG.call_with_distractor + CFG.refusal == 50
    assert len({e.id for e in golden}) == 50
    assert all(content_problem(e) is None for e in golden)
    assert sum(not e.target_calls for e in golden) == CFG.refusal


@pytest.mark.skipif(not DEV.is_file(), reason="processed data not built on this machine")
def test_committed_golden_set_matches_dev_and_seed() -> None:
    dev = read_jsonl(DEV)
    assert read_jsonl(GOLDEN) == build_golden(dev, CFG)
    test_path = DEV.with_name("test.jsonl")
    test_ids = {e.id for e in read_jsonl(test_path)}
    assert not {e.id for e in read_jsonl(GOLDEN)} & test_ids

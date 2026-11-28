from toolsense.data.split import (
    Split,
    SplitReport,
    assign_tools,
    deduplicate_prompts,
    example_tool_keys,
    limit_prompt_repeats,
    split_examples,
    tool_key,
)
from toolsense.schema import Example, Message, Tool, ToolCall


def ex(i: int, *names: str, call: bool = True) -> Example:
    return Example(
        id=f"e{i}",
        tools=[Tool(name=n) for n in names],
        messages=[Message(role="user", content=f"request {i}")],
        target_calls=[ToolCall(name=names[0])] if call else [],
    )


def corpus() -> list[Example]:
    out = [ex(i, f"tool_{i % 40}", call=i % 3 != 0) for i in range(400)]
    out += [ex(1000 + i, f"tool_{i % 40}", f"tool_{(i + 7) % 40}") for i in range(60)]
    return out


def test_tool_key_normalizes_case_and_whitespace() -> None:
    assert tool_key("  Get_Order ") == tool_key("get_order")


def test_every_tool_gets_exactly_one_split() -> None:
    data = corpus()
    assignment = assign_tools(data, 0.1, 0.1, seed=1, max_heldout_usage=1000)
    names = {k for e in data for k in example_tool_keys(e)}
    assert set(assignment) == names
    assert set(assignment.values()) <= {"train", "dev", "test"}


def test_assignment_is_deterministic_for_a_seed() -> None:
    data = corpus()
    a = assign_tools(data, 0.1, 0.1, seed=7, max_heldout_usage=1000)
    assert a == assign_tools(data, 0.1, 0.1, seed=7, max_heldout_usage=1000)
    assert a != assign_tools(data, 0.1, 0.1, seed=8, max_heldout_usage=1000)


def test_common_tools_always_go_to_train() -> None:
    data = [ex(i, "popular") for i in range(50)] + [ex(100 + i, f"rare_{i}") for i in range(50)]
    assignment = assign_tools(data, 0.2, 0.2, seed=0, max_heldout_usage=5)
    assert assignment["popular"] == "train"


def test_heldout_splits_do_not_overshoot_budget() -> None:
    data = corpus()
    splits, _ = split_examples(data, assign_tools(data, 0.1, 0.1, 3, 1000), seed=3)
    assert 0 < len(splits["dev"]) <= 0.1 * len(data) + 1
    assert 0 < len(splits["test"]) <= 0.1 * len(data) + 1


def test_examples_follow_their_tools_and_cross_split_is_dropped() -> None:
    data = [ex(0, "a"), ex(1, "b"), ex(2, "a", "b"), ex(3, "a", "A ")]
    assignment = {"a": "train", "b": "test"}
    splits, report = split_examples(data, assignment, seed=0)  # type: ignore[arg-type]
    assert [e.id for e in splits["train"]] == ["e0", "e3"]
    assert [e.id for e in splits["test"]] == ["e1"]
    assert report.cross_split == 1


def test_no_tool_name_in_two_splits() -> None:
    data = corpus()
    splits, report = split_examples(data, assign_tools(data, 0.1, 0.1, 5, 1000), seed=5)
    seen = {s: {k for e in splits[s] for k in example_tool_keys(e)} for s in splits}
    assert not seen["train"] & seen["dev"]
    assert not seen["train"] & seen["test"]
    assert not seen["dev"] & seen["test"]
    assert sum(len(v) for v in splits.values()) + report.cross_split == len(data)


def test_report_markdown_lists_all_splits() -> None:
    data = corpus()
    _, report = split_examples(data, assign_tools(data, 0.1, 0.1, 5, 1000), seed=5)
    md = report.to_markdown()
    assert "| train |" in md and "| dev |" in md and "| test |" in md
    assert report.to_dict()["seed"] == 5


def prompted(i: int, tool: str, prompt: str) -> Example:
    return Example(
        id=f"p{i}",
        tools=[Tool(name=tool)],
        messages=[Message(role="user", content=prompt)],
        target_calls=[],
    )


def test_limit_prompt_repeats_keeps_first_copies() -> None:
    data = [prompted(i, f"t{i}", "Order a pizza") for i in range(5)]
    data.append(prompted(9, "t9", "  order A PIZZA "))
    assert [e.id for e in limit_prompt_repeats(data, 2)] == ["p0", "p1"]


def test_deduplicate_prompts_removes_train_prompts_from_heldout() -> None:
    splits: dict[Split, list[Example]] = {
        "train": [prompted(i, "a", "order a pizza") for i in range(4)],
        "dev": [prompted(10, "b", "Order a pizza"), prompted(11, "b", "find a movie")],
        "test": [prompted(20, "c", "find a movie"), prompted(21, "c", "find a movie")],
    }
    report = SplitReport(seed=0)
    out = deduplicate_prompts(splits, train_max_per_prompt=3, report=report)
    assert len(out["train"]) == 3
    assert [e.id for e in out["dev"]] == []  # one prompt is in train, the other in test
    assert [e.id for e in out["test"]] == ["p20"]
    assert report.prompt_repeats_dropped == {"train": 1, "dev": 2, "test": 1}
    assert report.examples["test"] == 1


def test_style_variants_are_one_tool() -> None:
    names = ["calculate_tip", "calculateTip", "calculatetip", "calculate tip", "Calculate-Tips"]
    assert len({tool_key(n) for n in names}) == 1
    assert tool_key("get_order") != tool_key("get_orders_report")


def test_style_variants_always_share_a_split() -> None:
    data = [ex(i, n) for i, n in enumerate(["get_order", "getOrder", "get-orders", "GetOrder"])]
    data += [ex(10 + i, f"tool_{i}") for i in range(40)]
    for seed in range(20):
        assignment = assign_tools(data, 0.2, 0.2, seed, max_heldout_usage=10)
        splits, _ = split_examples(data, assignment, seed)
        homes = {s for s, exs in splits.items() for e in exs if e.id in {"e0", "e1", "e2", "e3"}}
        assert len(homes) == 1


def test_dev_drops_prompts_that_are_in_test() -> None:
    splits: dict[Split, list[Example]] = {
        "train": [],
        "dev": [prompted(1, "b", "find a movie"), prompted(2, "b", "book a table")],
        "test": [prompted(3, "c", "Find a  movie")],
    }
    out = deduplicate_prompts(splits, train_max_per_prompt=3, report=SplitReport(seed=0))
    assert [e.id for e in out["test"]] == ["p3"]
    assert [e.id for e in out["dev"]] == ["p2"]

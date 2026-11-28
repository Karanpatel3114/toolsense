from pathlib import Path

from augment_strategies import tools_and_call
from hypothesis import given, settings

from toolsense.augment.common import check_invariants, join_words, split_words
from toolsense.augment.config import AugmentConfig, SchemaPerturbationConfig
from toolsense.augment.schema import perturb_schema
from toolsense.config import load_config
from toolsense.schema import Example, Message, Tool, ToolCall

ROOT = Path(__file__).resolve().parents[1]
ALWAYS = SchemaPerturbationConfig(
    rename_function_prob=1.0,
    rename_param_prob=1.0,
    reword_description_prob=1.0,
    synonym_prob=0.7,
    suffix_prob=0.3,
)

ORDER = Example(
    id="ex1",
    tools=[
        Tool(
            name="get_order",
            description="Look up an order",
            parameters={
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "location": {"type": "string"}},
                "required": ["order_id"],
            },
        ),
        Tool(name="get_weather", parameters={"type": "object", "properties": {}}),
    ],
    messages=[Message(role="user", content="Where is order A1?")],
    target_calls=[ToolCall(name="get_order", arguments={"order_id": "A1", "location": "NYC"})],
)


def test_config_loads() -> None:
    cfg = load_config(ROOT / "configs" / "augment.yaml", AugmentConfig)
    assert 0 <= cfg.schema_perturbation.rename_function_prob <= 1


def test_word_splitting_and_joining() -> None:
    assert split_words("getOrderID") == ["get", "order", "id"]
    assert split_words("get_order-status") == ["get", "order", "status"]
    assert join_words(["get", "order"], "camel") == "getOrder"
    assert join_words(["get", "order"], "pascal") == "GetOrder"


def test_renames_are_consistent_between_tools_and_call() -> None:
    out = perturb_schema(ORDER, ALWAYS, seed=1)
    tool = next(t for t in out.tools if t.name == out.target_calls[0].name)
    assert set(out.target_calls[0].arguments) == set(tool.parameters["properties"])
    assert set(tool.parameters["required"]) <= set(tool.parameters["properties"])
    assert sorted(out.target_calls[0].arguments.values()) == ["A1", "NYC"]
    assert out.id == "ex1-schema"
    assert out.messages == ORDER.messages


def test_names_actually_change_and_differ_by_seed() -> None:
    names = {
        tuple(sorted(t.name for t in perturb_schema(ORDER, ALWAYS, s).tools)) for s in range(8)
    }
    assert len(names) > 1
    assert ("get_order", "get_weather") not in names


def test_deterministic_for_seed() -> None:
    assert perturb_schema(ORDER, ALWAYS, 5) == perturb_schema(ORDER, ALWAYS, 5)


def test_zero_probabilities_only_shuffle() -> None:
    never = SchemaPerturbationConfig(
        rename_function_prob=0,
        rename_param_prob=0,
        reword_description_prob=0,
        synonym_prob=0.7,
        suffix_prob=0.3,
    )
    out = perturb_schema(ORDER, never, seed=3)
    assert sorted(t.name for t in out.tools) == ["get_order", "get_weather"]
    assert out.target_calls == ORDER.target_calls


@settings(max_examples=150, deadline=None)
@given(ex=tools_and_call())
def test_perturbed_examples_always_pass_invariants(ex: Example) -> None:
    out = perturb_schema(check_invariants(ex), ALWAYS, seed=7)
    assert len(out.tools) == len(ex.tools)
    assert len({t.name for t in out.tools}) == len(out.tools)
    assert len(out.target_calls) == len(ex.target_calls)


def test_renames_never_produce_heldout_tool_names() -> None:
    from toolsense.data.split import tool_key

    forbidden = frozenset(
        {
            tool_key(n)
            for n in (
                "fetch_order",
                "retrieve_order",
                "lookup_order",
                "obtain_order",
                "get_order_fn",
                "get_order_tool",
                "get_order_api",
                "get_order_v2",
            )
        }
    )
    for seed in range(40):
        out = perturb_schema(ORDER, ALWAYS, seed, forbidden)
        assert not {tool_key(t.name) for t in out.tools} & forbidden
        assert out.target_calls[0].name in {t.name for t in out.tools}

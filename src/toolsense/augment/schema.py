"""Schema perturbation: rename functions and parameters, shuffle tools, reword descriptions.

Why: if training always shows ``get_weather(location=...)``, the model can memorize
names instead of reading the tool list, and then invent familiar names for unseen
tools. Renaming consistently (tool list *and* target call) forces it to copy names
from the schema it is given.
"""

import random
from typing import Any

from toolsense.augment.common import check_invariants, join_words, rng_for, split_words
from toolsense.augment.config import SchemaPerturbationConfig
from toolsense.data.split import tool_key
from toolsense.schema import Example, Tool, ToolCall

NAME = "schema"

VERB_SYNONYMS: dict[str, list[str]] = {
    "get": ["fetch", "retrieve", "lookup", "obtain"],
    "fetch": ["get", "retrieve"],
    "retrieve": ["get", "fetch"],
    "calculate": ["compute", "calc", "determine"],
    "compute": ["calculate"],
    "search": ["find", "lookup", "query"],
    "find": ["search", "locate", "lookup"],
    "create": ["make", "add", "new"],
    "generate": ["create", "produce", "make"],
    "convert": ["transform", "translate"],
    "check": ["verify", "validate", "test"],
    "send": ["dispatch", "deliver", "post"],
    "book": ["reserve", "schedule"],
    "add": ["insert", "append", "create"],
    "update": ["modify", "edit", "change"],
    "delete": ["remove", "erase"],
    "analyze": ["evaluate", "assess", "inspect"],
    "play": ["start", "stream"],
    "track": ["monitor", "follow"],
    "list": ["show", "enumerate"],
}
PARAM_SYNONYMS: dict[str, list[str]] = {
    "location": ["place", "city_name", "where"],
    "query": ["search_term", "keywords", "q"],
    "amount": ["value", "sum", "quantity"],
    "name": ["title", "label"],
    "date": ["day", "on_date"],
    "start": ["begin", "from"],
    "end": ["finish", "until"],
    "length": ["size"],
    "text": ["content", "input_text", "message"],
    "price": ["cost", "original_price"],
    "weight": ["mass"],
    "height": ["stature"],
    "email": ["email_address", "recipient_email"],
    "currency": ["currency_code"],
    "number": ["num", "value"],
    "category": ["topic", "genre"],
    "language": ["lang", "target_language"],
}
FUNCTION_STYLES = ("snake", "camel", "pascal")
PARAM_STYLES = ("snake", "camel")
FUNCTION_SUFFIXES = ("fn", "tool", "api", "v2")
DESCRIPTION_TEMPLATES = (
    "{d}",
    "Use this tool to {l}",
    "This function will {l}",
    "Tool: {d}",
    "{d} Call it only when needed.",
    "API endpoint. {d}",
)


def _rename(
    name: str,
    synonyms: dict[str, list[str]],
    rng: random.Random,
    cfg: SchemaPerturbationConfig,
    styles: tuple[str, ...],
    suffixes: tuple[str, ...] = (),
) -> str:
    """Swap a word for a synonym (or add a suffix), then change the naming style."""
    words = split_words(name) or [name]
    swappable = [i for i, w in enumerate(words) if w in synonyms]
    if swappable and rng.random() < cfg.synonym_prob:
        i = rng.choice(swappable)
        words[i] = rng.choice(synonyms[words[i]])
    elif suffixes and rng.random() < cfg.suffix_prob:
        words = [*words, rng.choice(suffixes)]
    return join_words(words, rng.choice(styles))


def _unique(candidate: str, taken: set[str], original: str) -> str:
    """Avoid clashing with names already used in the same tool list or object."""
    if candidate == original or candidate not in taken:
        return candidate
    i = 2
    while f"{candidate}{i}" in taken:
        i += 1
    return f"{candidate}{i}"


def _reword(description: str, rng: random.Random) -> str:
    d = description.strip()
    if not d:
        return d
    if d[-1] not in ".!?":
        d += "."
    lowered = d[0].lower() + d[1:]
    return rng.choice(DESCRIPTION_TEMPLATES).format(d=d, l=lowered)


def _perturb_params(
    params: dict[str, Any], cfg: SchemaPerturbationConfig, rng: random.Random
) -> tuple[dict[str, Any], dict[str, str]]:
    """Rename top-level properties; return the new schema and the old-to-new mapping."""
    props = params.get("properties")
    if not isinstance(props, dict) or not props:
        return params, {}
    mapping: dict[str, str] = {}
    taken = set(props)
    for old in props:
        if rng.random() < cfg.rename_param_prob:
            new = _unique(_rename(old, PARAM_SYNONYMS, rng, cfg, PARAM_STYLES), taken, old)
            taken.add(new)
            mapping[old] = new
    if not mapping:
        return params, {}
    new_params = dict(params)
    new_params["properties"] = {mapping.get(k, k): v for k, v in props.items()}
    if isinstance(params.get("required"), list):
        new_params["required"] = [mapping.get(k, k) for k in params["required"]]
    return new_params, mapping


def perturb_schema(
    ex: Example,
    cfg: SchemaPerturbationConfig,
    seed: int,
    forbidden: frozenset[str] = frozenset(),
) -> Example:
    """Return a renamed, shuffled copy of ``ex`` whose target still matches its tools.

    ``forbidden`` holds normalized names of dev and test tools (``tool_key``); a rename
    that would produce one of them is dropped, so augmentation never leaks held-out tools.
    """
    rng = rng_for(seed, ex.id, NAME)
    taken = {t.name for t in ex.tools}
    new_tools: list[Tool] = []
    name_map: dict[str, str] = {}
    param_maps: dict[str, dict[str, str]] = {}
    for tool in ex.tools:
        name = tool.name
        if rng.random() < cfg.rename_function_prob:
            new_name = _rename(
                tool.name, VERB_SYNONYMS, rng, cfg, FUNCTION_STYLES, FUNCTION_SUFFIXES
            )
            candidate = _unique(new_name, taken, tool.name)
            if tool_key(candidate) not in forbidden:
                name = candidate
                taken.add(name)
        params, param_maps[tool.name] = _perturb_params(tool.parameters, cfg, rng)
        description = tool.description
        if rng.random() < cfg.reword_description_prob:
            description = _reword(description, rng)
        name_map[tool.name] = name
        new_tools.append(Tool(name=name, description=description, parameters=params))
    rng.shuffle(new_tools)
    new_calls = [
        ToolCall(
            name=name_map[c.name],
            arguments={param_maps[c.name].get(k, k): v for k, v in c.arguments.items()},
        )
        for c in ex.target_calls
    ]
    out = Example(
        id=f"{ex.id}-{NAME}", tools=new_tools, messages=ex.messages, target_calls=new_calls
    )
    return check_invariants(out)

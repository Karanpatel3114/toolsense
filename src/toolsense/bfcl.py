"""Load the pinned Berkeley Function Calling Leaderboard (BFCL) single-turn categories.

BFCL (Gorilla project, UC Berkeley, Apache 2.0) ships its data inside the ``bfcl-eval``
wheel on PyPI. Installing that package would pull in many heavy, unrelated dependencies,
so the pinned wheel is downloaded, checked against its SHA-256, and read as a zip file.

Each question becomes an :class:`Example` in our format so it can be prompted like
any other example, plus BFCL's ground truth (several acceptable values per argument),
which the BFCL scorer (M3.5) uses. For our prompt format (D-004), parameter types are
converted from BFCL's Python names to JSON Schema (``dict`` -> ``object``, ``float`` ->
``number``, ``tuple`` -> ``array``, ``any`` -> no type). BFCL's own prompting path puts
the raw definitions in the prompt instead, so scores use BFCL's checker but are not
directly comparable with leaderboard numbers (D-028). The checker always uses BFCL's
original definitions (``BfclItem.functions``).
"""

import hashlib
import json
import logging
import random
import zipfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolsense.config import StrictModel
from toolsense.schema import Example, Message, Tool, ToolCall

logger = logging.getLogger(__name__)

Category = Literal["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array"}
GroundTruth = list[dict[str, dict[str, list[Any]]]]


class BfclConfig(StrictModel):
    version: str
    wheel_url: str = Field(pattern=r"^https://files\.pythonhosted\.org/")
    wheel_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    data_prefix: str
    categories: list[Category]
    cache_dir: Path
    # A fixed, seeded subset used for all tuning; the full set is run only at M5 and M12.
    dev_per_category: int = Field(gt=0)
    dev_seed: int


class BfclItem(BaseModel):
    """One BFCL question in our format, with BFCL's ground truth for scoring."""

    model_config = ConfigDict(frozen=True)

    category: Category
    example: Example
    ground_truth: GroundTruth  # empty for irrelevance: the right answer is no call
    functions: list[dict[str, Any]]  # BFCL's original definitions, used by the checker


class ChecksumError(ValueError):
    pass


def to_json_schema(schema: Any) -> Any:
    """Convert BFCL's Python type names to JSON Schema, recursively."""
    if isinstance(schema, list):
        return [to_json_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: to_json_schema(v) for k, v in schema.items() if k != "type"}
    kind = schema.get("type")
    if isinstance(kind, str) and kind != "any":
        out["type"] = TYPE_MAP.get(kind, kind)
    if "properties" in schema and isinstance(schema["properties"], dict):
        out["properties"] = {k: to_json_schema(v) for k, v in schema["properties"].items()}
    return out


def download_wheel(cfg: BfclConfig) -> Path:
    """Download the pinned wheel once into the cache, and verify its SHA-256."""
    path = cfg.cache_dir / cfg.wheel_url.rsplit("/", 1)[1]
    if not path.is_file():
        from urllib.request import urlopen

        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(cfg.wheel_url, timeout=60) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != cfg.wheel_sha256:
        path.unlink()
        raise ChecksumError(f"{path.name} has sha256 {digest}, expected {cfg.wheel_sha256}")
    return path


def _read_jsonl(archive: zipfile.ZipFile, name: str) -> list[dict[str, Any]]:
    with archive.open(name) as f:
        return [json.loads(line) for line in f.read().decode("utf-8").splitlines() if line.strip()]


def _first_call(answer: dict[str, dict[str, list[Any]]]) -> ToolCall:
    """A representative gold call: first acceptable value per argument, optional ones omitted."""
    ((name, params),) = answer.items()
    args = {k: v[0] for k, v in params.items() if v and v[0] != ""}
    return ToolCall(name=name, arguments=args)


def load_category(wheel: Path, cfg: BfclConfig, category: Category) -> list[BfclItem]:
    with zipfile.ZipFile(wheel) as archive:
        questions = _read_jsonl(archive, f"{cfg.data_prefix}/BFCL_v4_{category}.json")
        answers: dict[str, GroundTruth] = {}
        if category != "irrelevance":
            rows = _read_jsonl(
                archive, f"{cfg.data_prefix}/possible_answer/BFCL_v4_{category}.json"
            )
            answers = {r["id"]: r["ground_truth"] for r in rows}
    items = []
    for q in questions:
        turns = q["question"]
        if len(turns) != 1 or any(m["role"] != "user" for m in turns[0]):
            raise ValueError(f"{q['id']}: expected one user turn")
        truth = answers.get(q["id"], [])
        if category != "irrelevance" and not truth:
            raise ValueError(f"{q['id']}: missing ground truth")
        tools = [
            Tool(
                name=f["name"],
                description=f.get("description", ""),
                parameters=to_json_schema(f["parameters"]),
            )
            for f in q["function"]
        ]
        example = Example(
            id=q["id"],
            tools=tools,
            messages=[Message(role="user", content=m["content"]) for m in turns[0]],
            target_calls=[_first_call(a) for a in truth],
        )
        items.append(
            BfclItem(
                category=category, example=example, ground_truth=truth, functions=q["function"]
            )
        )
    return items


def load_bfcl(cfg: BfclConfig, subset: Literal["dev", "full"]) -> list[BfclItem]:
    """Load every configured category; ``dev`` is the fixed seeded tuning subset."""
    wheel = download_wheel(cfg)
    items: list[BfclItem] = []
    for category in cfg.categories:
        cat_items = load_category(wheel, cfg, category)
        if subset == "dev":
            rng = random.Random(f"{cfg.dev_seed}:{category}")
            chosen = sorted(
                rng.sample(range(len(cat_items)), min(cfg.dev_per_category, len(cat_items)))
            )
            cat_items = [cat_items[i] for i in chosen]
        items += cat_items
        logger.info("BFCL %s: %d questions (%s)", category, len(cat_items), subset)
    return items

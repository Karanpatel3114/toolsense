import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from toolsense.bfcl import (
    BfclConfig,
    ChecksumError,
    download_wheel,
    load_bfcl,
    load_category,
    to_json_schema,
)
from toolsense.schema import ToolCall

PREFIX = "bfcl_eval/data"
FUNC = {
    "name": "math.hypot",
    "description": "Hypotenuse",
    "parameters": {
        "type": "dict",
        "properties": {
            "x": {"type": "integer"},
            "y": {"type": "float"},
            "pair": {"type": "tuple", "items": {"type": "integer"}},
            "anything": {"type": "any"},
            "opts": {"type": "dict", "properties": {"z": {"type": "float"}}},
        },
        "required": ["x", "y"],
    },
}


def question(i: int, cat: str) -> dict[str, object]:
    return {
        "id": f"{cat}_{i}",
        "question": [[{"role": "user", "content": f"hypot {i}"}]],
        "function": [FUNC],
    }


def make_wheel(tmp: Path, n: int = 5) -> Path:
    path = tmp / "bfcl_eval-0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        for cat in ("simple_python", "irrelevance"):
            z.writestr(
                f"{PREFIX}/BFCL_v4_{cat}.json",
                "\n".join(json.dumps(question(i, cat)) for i in range(n)),
            )
        answers = [
            {
                "id": f"simple_python_{i}",
                "ground_truth": [{"math.hypot": {"x": [i], "y": [4.0, 4], "pair": ["", [1, 2]]}}],
            }
            for i in range(n)
        ]
        z.writestr(
            f"{PREFIX}/possible_answer/BFCL_v4_simple_python.json",
            "\n".join(map(json.dumps, answers)),
        )
    return path


def config(wheel: Path, per_cat: int = 2) -> BfclConfig:
    return BfclConfig(
        version="0",
        wheel_url=f"https://files.pythonhosted.org/x/{wheel.name}",
        wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
        data_prefix=PREFIX,
        categories=["simple_python", "irrelevance"],
        cache_dir=wheel.parent,
        dev_per_category=per_cat,
        dev_seed=1,
    )


def test_to_json_schema_converts_python_types() -> None:
    schema = to_json_schema(FUNC["parameters"])
    assert schema["type"] == "object"
    props = schema["properties"]
    assert props["y"]["type"] == "number" and props["pair"]["type"] == "array"
    assert "type" not in props["anything"]
    assert (
        props["opts"]["type"] == "object" and props["opts"]["properties"]["z"]["type"] == "number"
    )
    assert schema["required"] == ["x", "y"]


def test_load_category_converts_questions_and_ground_truth(tmp_path: Path) -> None:
    wheel = make_wheel(tmp_path)
    items = load_category(wheel, config(wheel), "simple_python")
    assert len(items) == 5
    first = items[1]
    assert first.example.messages[0].content == "hypot 1"
    assert first.example.target_calls == [ToolCall(name="math.hypot", arguments={"x": 1, "y": 4.0})]
    assert first.ground_truth[0]["math.hypot"]["y"] == [4.0, 4]
    irrelevant = load_category(wheel, config(wheel), "irrelevance")
    assert all(i.example.target_calls == [] and i.ground_truth == [] for i in irrelevant)


def test_dev_subset_is_fixed_and_smaller(tmp_path: Path) -> None:
    wheel = make_wheel(tmp_path)
    cfg = config(wheel, per_cat=2)
    dev = load_bfcl(cfg, "dev")
    assert len(dev) == 4
    assert [i.example.id for i in dev] == [i.example.id for i in load_bfcl(cfg, "dev")]
    assert len(load_bfcl(cfg, "full")) == 10


def test_wrong_checksum_is_rejected(tmp_path: Path) -> None:
    wheel = make_wheel(tmp_path)
    cfg = config(wheel).model_copy(update={"wheel_sha256": "0" * 64})
    with pytest.raises(ChecksumError):
        download_wheel(cfg)
    assert not wheel.exists()  # a bad file is removed so it is downloaded again


def test_multi_turn_questions_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "w.whl"
    bad = question(0, "irrelevance") | {
        "question": [[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]]
    }
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{PREFIX}/BFCL_v4_irrelevance.json", json.dumps(bad))
    with pytest.raises(ValueError, match="one user turn"):
        load_category(path, config(path), "irrelevance")

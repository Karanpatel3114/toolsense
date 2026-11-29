"""Every Kaggle notebook's code cells must be valid Python (shell and magic lines aside)."""

import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks" / "kaggle").glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_parse(path: Path) -> None:
    for i, cell in enumerate(json.loads(path.read_text())["cells"]):
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).splitlines()
        source = "\n".join(line for line in lines if not line.lstrip().startswith(("!", "%")))
        try:
            ast.parse(source)
        except SyntaxError as e:
            pytest.fail(f"{path.name} cell {i}: {e}")

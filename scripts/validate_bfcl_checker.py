"""Check that toolsense.bfcl_checker gives the same verdicts as BFCL's own AST checker.

Usage (Mac, light): ``uv run python scripts/validate_bfcl_checker.py``

BFCL's ``ast_checker.py`` is read from the pinned, hash-checked bfcl-eval wheel. Its only
heavy import, the model registry, is replaced by a stub (no model in this project needs
BFCL's dot-to-underscore name conversion), and its small helper modules are used as is.
For every question in the simple, multiple and parallel categories, many answers are
generated (the ground truth with each acceptable value, omitted optional parameters,
missing, extra, renamed or retyped arguments, reordered or dropped parallel calls), both
checkers score them, and any disagreement is listed. Writes
docs/notes/bfcl-checker-validation.md.
"""

import copy
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from toolsense.bfcl import BfclConfig, BfclItem, download_wheel, load_bfcl
from toolsense.bfcl_checker import ast_check
from toolsense.config import read_yaml

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "notes" / "bfcl-checker-validation.md"
BFCL_FILES = (
    "bfcl_eval/constants/enums.py",
    "bfcl_eval/constants/type_mappings.py",
    "bfcl_eval/eval_checker/ast_eval/ast_checker.py",
    "bfcl_eval/eval_checker/ast_eval/type_convertor/java_type_converter.py",
    "bfcl_eval/eval_checker/ast_eval/type_convertor/js_type_converter.py",
)
STUB = (
    "from collections import defaultdict\nfrom types import SimpleNamespace\n"
    "MODEL_CONFIG_MAPPING = defaultdict(lambda: SimpleNamespace(underscore_to_dot=False))\n"
)


def import_bfcl_checker(wheel: Path, workdir: Path) -> Any:
    with zipfile.ZipFile(wheel) as archive:
        for name in BFCL_FILES:
            archive.extract(name, workdir)
    for package in (
        "bfcl_eval",
        "bfcl_eval/constants",
        "bfcl_eval/eval_checker",
        "bfcl_eval/eval_checker/ast_eval",
        "bfcl_eval/eval_checker/ast_eval/type_convertor",
    ):
        (workdir / package / "__init__.py").touch()
    (workdir / "bfcl_eval/constants/model_config.py").write_text(STUB)
    sys.path.insert(0, str(workdir))
    from bfcl_eval.constants.enums import Language  # type: ignore[import-not-found]
    from bfcl_eval.eval_checker.ast_eval import ast_checker  # type: ignore[import-not-found]

    return SimpleNamespace(check=ast_checker.ast_checker, python=Language.PYTHON)


def gold(answer: dict[str, dict[str, list[Any]]], pick: int = 0) -> dict[str, dict[str, Any]]:
    ((name, params),) = answer.items()
    args = {}
    for k, options in params.items():
        values = [v for v in options if v != ""]
        if values:
            args[k] = values[min(pick, len(values) - 1)]
    return {name: args}


def variants(item: BfclItem) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    answers = item.ground_truth
    base = [gold(a) for a in answers]
    yield "gold", base
    for pick in (1, 2):
        yield "alternative values", [gold(a, pick) for a in answers]
    yield "parallel reversed", base[::-1]
    yield "one call dropped", base[:-1]
    yield "one call duplicated", base + base[:1]
    yield "no calls", []
    for i, call in enumerate(base):
        ((name, args),) = call.items()
        options = next(iter(answers[i].values()))

        def edit(
            new_args: dict[str, Any], new_name: str = name, index: int = i
        ) -> list[dict[str, Any]]:
            out = copy.deepcopy(base)
            out[index] = {new_name: new_args}
            return out

        yield "wrong function name", edit(args, name + "_x")
        yield "extra parameter", edit({**args, "unexpected_param": 1})
        for k, v in args.items():
            yield "parameter dropped", edit({a: b for a, b in args.items() if a != k})
            if isinstance(v, str):
                yield "string case and punctuation", edit({**args, k: v.upper().replace(" ", "_")})
                yield "wrong string", edit({**args, k: v + " zzz"})
                yield "string as number", edit({**args, k: 7})
            elif isinstance(v, bool):
                yield "bool as int", edit({**args, k: int(v)})
                yield "bool flipped", edit({**args, k: not v})
            elif isinstance(v, int):
                yield "int as float", edit({**args, k: float(v)})
                yield "int plus one", edit({**args, k: v + 1})
                yield "int as string", edit({**args, k: str(v)})
            elif isinstance(v, float):
                yield "float as int", edit({**args, k: int(v)})
                yield "float changed", edit({**args, k: v + 0.5})
            elif isinstance(v, list):
                yield "list reversed", edit({**args, k: v[::-1]})
                yield "list emptied", edit({**args, k: []})
                if v and isinstance(v[0], str):
                    yield "list strings upper", edit({**args, k: [s.upper() for s in v]})
            elif isinstance(v, dict):
                yield "dict key dropped", edit({**args, k: dict(list(v.items())[1:])})
                yield "dict extra key", edit({**args, k: {**v, "zz": 1}})
        for k, opts in options.items():
            if "" in opts and k not in args:
                yield (
                    "optional given its first value",
                    edit({**args, k: next((o for o in opts if o != ""), 0)}),
                )


def main() -> None:
    cfg = BfclConfig.model_validate(read_yaml(ROOT / "configs" / "eval.yaml")["bfcl"])
    items = [i for i in load_bfcl(cfg, "full") if i.category != "irrelevance"]
    with tempfile.TemporaryDirectory() as tmp:
        bfcl = import_bfcl_checker(download_wheel(cfg), Path(tmp))
        totals: Counter[str] = Counter()
        valid_counts: Counter[str] = Counter()
        disagreements: list[str] = []
        for item in items:
            for kind, output in variants(item):
                theirs = bfcl.check(
                    item.functions, output, item.ground_truth, bfcl.python, item.category, "stub"
                )["valid"]
                ours = ast_check(item.functions, output, item.ground_truth, item.category)[0]
                totals[kind] += 1
                valid_counts[kind] += theirs
                if theirs != ours:
                    disagreements.append(f"{item.example.id} | {kind} | BFCL={theirs} ours={ours}")
    n = sum(totals.values())
    lines = [
        "# BFCL checker validation",
        "",
        "`toolsense.bfcl_checker` compared with BFCL's own `ast_checker` "
        f"(bfcl-eval {cfg.version}) on {len(items)} questions (simple_python, multiple, "
        f"parallel, parallel_multiple) and {n} generated answers. Produced by "
        "`uv run python scripts/validate_bfcl_checker.py`.",
        "",
        f"**Disagreements: {len(disagreements)} of {n}.**",
        "",
        "| Answer type | Answers | Judged valid by BFCL |",
        "|---|---|---|",
        *[f"| {k} | {totals[k]} | {valid_counts[k]} |" for k in sorted(totals)],
        "",
        "Irrelevance questions are not compared: ToolSense deliberately requires a valid `[]` "
        "there, while BFCL accepts any output without a call, including unparseable text "
        "(D-029).",
    ]
    if disagreements:
        lines += ["", "## Disagreements", "", *disagreements[:200]]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"{len(disagreements)} disagreements out of {n} answers; report: {REPORT}")


if __name__ == "__main__":
    main()

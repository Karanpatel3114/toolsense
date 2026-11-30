"""Print the final results tables (M12) as Markdown, straight from committed metrics.json files.

Usage: ``uv run python scripts/final_tables.py --final <commit7>``

The base model and Qwen3-8B come from the M5 baseline runs; the trained models from the
final evaluation (11_final_eval) at ``--final``. No number is typed by hand.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
BASELINES = {"phi4mini_base": ("e87ed15", "8a004cb"), "qwen3_8b": ("e87ed15", "8a004cb")}
NAMES = {
    "phi4mini_base": "Phi-4-mini (base)",
    "qwen3_8b": "Qwen3-8B (2x larger)",
    "sft_plain": "**ToolSense (SFT, shipped)**",
    "sft_augmented": "SFT + augmentation",
    "dpo": "SFT + DPO",
}


def metrics(commit: str, model: str, split: str) -> dict[str, dict[str, float]] | None:
    found = sorted(RESULTS.glob(f"*-{commit}-{model}-{split}"))
    if not found:
        return None
    data: dict[str, dict[str, float]] = json.loads((found[-1] / "metrics.json").read_text())[
        "metrics"
    ]
    return data


def pct(m: dict[str, dict[str, float]] | None, key: str, ci: bool = False) -> str:
    if m is None or key not in m:
        return "-"
    v = m[key]
    text = f"{100 * v['value']:.1f}%"
    return text + (f" [{100 * v['low']:.1f}, {100 * v['high']:.1f}]" if ci else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", required=True, help="commit of the 11_final_eval run")
    args = parser.parse_args()
    runs = {m: c for m, c in BASELINES.items()} | {
        m: (args.final, args.final) for m in ("sft_plain", "sft_augmented", "dpo")
    }
    print("| | Exact match | Correct calls | Correct `[]` | Valid JSON | Hallucinated names |")
    print("|---|---|---|---|---|---|")
    for model, (test_commit, _) in runs.items():
        m = metrics(test_commit, model, "test")
        n = "" if m is None else f" (n={m['exact_match']['n']:.0f})"
        print(
            f"| {NAMES[model]}{n if model == 'phi4mini_base' else ''} | "
            f"{pct(m, 'exact_match', ci=True)} | {pct(m, 'exact_match_calls')} | "
            f"{pct(m, 'refusal_accuracy')} | {pct(m, 'valid_json')} | "
            f"{pct(m, 'hallucinated_name_rate')} |"
        )
    print()
    print("| | AST mean | Simple | Multiple | Parallel | Parallel multiple | Irrelevance |")
    print("|---|---|---|---|---|---|---|")
    for model, (_, bfcl_commit) in runs.items():
        m = metrics(bfcl_commit, model, "bfcl_full")
        if m is None:
            continue
        cells = [pct(m, "bfcl_ast_mean", ci=True)] + [
            pct(m, f"bfcl_{c}")
            for c in ("simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance")
        ]
        print(f"| {NAMES[model]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

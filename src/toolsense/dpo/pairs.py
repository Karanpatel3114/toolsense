"""Build DPO pairs from the SFT model's answers on train prompts (M10.2, on the Mac).

A pair is the prompt, the gold answer as "chosen" and the model's own wrong answer as
"rejected". Prompts it already answers exactly right are skipped. Answers that aren't
valid JSON are kept as rejected too (format errors are mistakes worth unlearning), and the
report counts every error type.
"""

from collections import Counter
from collections.abc import Sequence
from typing import Any

from toolsense.evaluate import Prediction, error_type, parse_prediction
from toolsense.prompting import example_messages, target_text
from toolsense.schema import Example


def build_pairs(
    examples: Sequence[Example], predictions: dict[str, Prediction]
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Pairs in TRL's conversational format, and the error-type counts of all answers."""
    pairs: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for ex in examples:
        pred = predictions.get(ex.id)
        if pred is None:
            continue
        kind = error_type(ex, parse_prediction(pred, ex))
        counts[kind] += 1
        if kind == "correct" or pred.error or not pred.output.strip():
            continue
        pairs.append(
            {
                "id": ex.id,
                "error_type": kind,
                "prompt": example_messages(ex),
                "chosen": [{"role": "assistant", "content": target_text(ex.target_calls)}],
                "rejected": [{"role": "assistant", "content": pred.output.strip()}],
            }
        )
    return pairs, counts


def report(pairs: Sequence[dict[str, Any]], counts: Counter[str]) -> str:
    total = sum(counts.values())
    lines = [
        "# DPO pairs report",
        "",
        f"- Train prompts answered by the SFT model: {total}",
        f"- Answered exactly right (skipped): {counts.get('correct', 0)}",
        f"- Pairs (gold = chosen, the model's wrong answer = rejected): {len(pairs)}",
        "",
        "| Error type | Answers | Pairs |",
        "|---|---|---|",
    ]
    per_type = Counter(p["error_type"] for p in pairs)
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if kind != "correct":
            lines.append(f"| {kind} | {n} | {per_type.get(kind, 0)} |")
    return "\n".join(lines) + "\n"

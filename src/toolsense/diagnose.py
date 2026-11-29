"""Find out why a fine-tuned adapter garbles tool and argument names (Kaggle GPU only).

After SFT, about 30% of dev calls had names like ``search_ events`` or ``calculate_fuel__cost``
that never appear in the training data (D-034). This runs the same adapter on the same dev
examples under different engines, one engine per process so Unsloth's global patches can't
leak into the plain transformers + PEFT run::

    python -m toolsense.diagnose --engine unsloth --batch 8 --out unsloth_4bit_b8.json
    python -m toolsense.diagnose --engine peft --quant fp16 --batch 8 --out peft_fp16_b8.json

Each run writes the outputs and a report: valid JSON, exact match, calls with a name not in
the tool list, and calls with an argument key not in the tool's schema.
"""

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from toolsense.config import load_config
from toolsense.eval_config import EvalConfig, GenerationConfig, ModelSpec
from toolsense.generate import GenerateBatch, generate_predictions, load_examples, load_generator
from toolsense.hub import owner_repo
from toolsense.metrics import score_example
from toolsense.parsing import parse_output
from toolsense.prompting import ChatTokenizer, example_messages, render_prompt
from toolsense.schema import Example

logger = logging.getLogger(__name__)

Engine = Literal["unsloth", "peft"]
Quant = Literal["4bit", "fp16"]


def longest_call_examples(examples: Sequence[Example], n: int) -> list[Example]:
    """The ``n`` call examples with the longest prompts (where garbling was most common)."""
    calls = [ex for ex in examples if ex.target_calls]
    size = {ex.id: len(json.dumps(example_messages(ex))) for ex in calls}
    return sorted(calls, key=lambda ex: (-size[ex.id], ex.id))[:n]


def corruption_report(examples: Sequence[Example], outputs: Sequence[str]) -> dict[str, Any]:
    """Counts of garbled names and argument keys, against each example's own tools."""
    n_calls = bad_names = bad_keys = valid = exact = 0
    for ex, output in zip(examples, outputs, strict=True):
        parsed = parse_output(output, ex.tools)
        score = score_example(ex, parsed)
        valid += score.valid_json
        exact += score.exact_match
        tools = {t.name: t for t in ex.tools}
        for call in parsed.calls:
            n_calls += 1
            tool = tools.get(call.name)
            if tool is None:
                bad_names += 1
                continue
            props = (tool.parameters or {}).get("properties", {})
            bad_keys += any(key not in props for key in call.arguments)
    return {
        "examples": len(examples),
        "valid_json": valid,
        "exact_match": exact,
        "calls": n_calls,
        "unknown_name_calls": bad_names,
        "unknown_key_calls": bad_keys,
    }


def peft_generator(
    adapter_repo: str, revision: str, base: ModelSpec, quant: Quant, gen: GenerationConfig
) -> tuple[ChatTokenizer, GenerateBatch]:
    """Plain transformers + PEFT (no Unsloth), with the BASE model's own tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    # fp16 everywhere (T4s have no bf16), matching Unsloth and training.
    kwargs: dict[str, Any] = {
        "revision": base.revision,
        "device_map": {"": 0},
        "dtype": torch.float16,
    }
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(base.repo_id, **kwargs)
    model = PeftModel.from_pretrained(model, adapter_repo, revision=revision)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(base.repo_id, revision=base.revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def generate_batch(prompts: list[str]) -> list[str]:
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=gen.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        return [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

    chat: ChatTokenizer = tokenizer
    return chat, generate_batch


def run(
    config_path: str | Path,
    adapter: str,
    engine: Engine,
    quant: Quant,
    batch: int,
    n: int,
    out: Path,
    cache: Path = Path("/kaggle/working/data"),
) -> dict[str, Any]:
    cfg = load_config(config_path, EvalConfig)
    base = cfg.models["phi4mini_base"]
    examples = longest_call_examples(load_examples("dev", cfg, cache), n)
    # The adapter's pinned revision from the eval config, so a re-run uses the same weights.
    pinned = [s for s in cfg.models.values() if s.adapter and s.repo_id == adapter]
    revision = pinned[0].revision if pinned else "main"
    if engine == "unsloth":
        if quant != "4bit":
            raise ValueError("the Unsloth engine is only tested in 4-bit (as in training)")
        spec = ModelSpec(
            repo_id=adapter, revision=revision, adapter=True, load_in_4bit=True, max_seq_length=2048
        )
        render, generate_batch, info = load_generator(spec, cfg.generation)
    else:
        chat, generate_batch = peft_generator(
            owner_repo(adapter), revision, base, quant, cfg.generation
        )
        info = {"adapter_base_model": f"{base.repo_id}@{base.revision}"}

        def render(ex: Example) -> str:
            return render_prompt(example_messages(ex), chat)

    # So the reports can show every engine saw exactly the same prompts.
    prompts_sha256 = hashlib.sha256("\n".join(map(render, examples)).encode()).hexdigest()
    t0 = time.time()
    preds = generate_predictions(examples, render, generate_batch, batch)
    outputs = [p.output or "" for p in preds]
    report = {
        "adapter": adapter,
        "engine": engine,
        "quant": quant,
        "batch": batch,
        "adapter_revision": revision,
        "minutes": round((time.time() - t0) / 60, 1),
        "prompts_sha256": prompts_sha256,
        **info,
        **corruption_report(examples, outputs),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"report": report, "ids": [e.id for e in examples], "outputs": outputs}) + "\n"
    )
    logger.info("%s", report)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--adapter", default="toolsense-phi4mini-sft-plain")
    parser.add_argument("--engine", choices=["unsloth", "peft"], required=True)
    parser.add_argument("--quant", choices=["4bit", "fp16"], default="4bit")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/kaggle/working/data"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if args.engine == "unsloth":
        import unsloth  # noqa: F401  (first, so its patches apply as in evaluation)
    run(
        args.config, args.adapter, args.engine, args.quant, args.batch, args.n, args.out, args.cache
    )


if __name__ == "__main__":
    main()

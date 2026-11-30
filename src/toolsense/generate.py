"""Generate predictions for any model and split on a Kaggle GPU (never on the Mac).

Run from a notebook, ONE MODEL PER PROCESS (D-034: generating in the process that just
trained an adapter garbled names; a fresh process doesn't)::

    !python -m toolsense.generate --model sft_plain --splits dev bfcl_dev --commit $COMMIT
    !python -m toolsense.generate --model sft_plain --adapter-dir /kaggle/working/.../adapter ...

or in Python with ``run(...)``.

Every model gets the same prompt (``toolsense.prompting``), greedy decoding and
``max_new_tokens``. Output is a run folder (``run.json`` + ``predictions.jsonl``) that
``python -m toolsense.evaluate`` scores on the Mac. A batch that fails (for example out
of memory) is retried one example at a time, and an example that still fails is recorded
with its error, so it counts as wrong instead of disappearing.
"""

import argparse
import datetime as dt
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from toolsense.bfcl import load_bfcl
from toolsense.config import load_config
from toolsense.data.build import read_jsonl
from toolsense.data.load import sha256_of
from toolsense.eval_config import EvalConfig, GenerationConfig, ModelSpec
from toolsense.evaluate import Prediction, RunInfo, SplitName
from toolsense.hub import fetch, owner_repo
from toolsense.prompting import PROMPT_VERSION, ChatTokenizer, example_messages, render_prompt
from toolsense.schema import Example

logger = logging.getLogger(__name__)

GenerateBatch = Callable[[list[str]], list[str]]


def generate_predictions(
    examples: Sequence[Example],
    render: Callable[[Example], str],
    generate_batch: GenerateBatch,
    batch_size: int,
) -> list[Prediction]:
    """Run batched generation; per-example latency is the batch time divided by its size."""
    preds: list[Prediction] = []
    for start in range(0, len(examples), batch_size):
        batch = list(examples[start : start + batch_size])
        prompts = [render(ex) for ex in batch]
        t0 = time.perf_counter()
        try:
            outputs = generate_batch(prompts)
            if len(outputs) != len(batch):
                raise RuntimeError(f"got {len(outputs)} outputs for {len(batch)} prompts")
            per = (time.perf_counter() - t0) / len(batch)
            preds += [
                Prediction(id=ex.id, output=o, latency_s=per)
                for ex, o in zip(batch, outputs, strict=True)
            ]
        except Exception as batch_error:
            logger.warning("batch at %d failed (%s); retrying one by one", start, batch_error)
            for ex, prompt in zip(batch, prompts, strict=True):
                t1 = time.perf_counter()
                try:
                    (output,) = generate_batch([prompt])
                    preds.append(
                        Prediction(id=ex.id, output=output, latency_s=time.perf_counter() - t1)
                    )
                except Exception as e:
                    preds.append(Prediction(id=ex.id, error=f"{type(e).__name__}: {e}"[:300]))
        logger.info("generated %d / %d", len(preds), len(examples))
    return preds


def write_run(out_dir: Path, info: RunInfo, preds: Sequence[Prediction]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(json.dumps(info.model_dump(), indent=2) + "\n")
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(p.model_dump_json() + "\n")
    return out_dir


LoadedModel = tuple[Callable[[Example], str], GenerateBatch, dict[str, Any]]
LIBRARIES = ("torch", "transformers", "unsloth", "peft", "bitsandbytes", "trl")
HELD_OUT_SPLITS = frozenset({"test", "bfcl_full"})


def load_generator(spec: ModelSpec, gen: GenerationConfig) -> LoadedModel:
    """Load a model with Unsloth (4-bit); return (render, generate_batch, loaded-model info)."""
    import torch
    from unsloth import FastLanguageModel  # before transformers/TRL/PEFT so its patches apply

    name = owner_repo(spec.repo_id) if spec.adapter else spec.repo_id
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=name,
        revision=spec.revision,
        use_exact_model_name=True,  # honour the pinned repo and revision (no mirror swap)
        max_seq_length=spec.max_seq_length,
        load_in_4bit=spec.load_in_4bit,
        dtype=None,
    )
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    chat: ChatTokenizer = tokenizer
    info: dict[str, Any] = {}
    peft_config = getattr(model, "peft_config", None)
    if peft_config:  # an adapter: record the base model it actually loaded
        info["adapter_base_model"] = next(iter(peft_config.values())).base_model_name_or_path

    def render(ex: Example) -> str:
        return render_prompt(example_messages(ex), chat, spec.template_kwargs)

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

    return render, generate_batch, info


def load_examples(split: SplitName, cfg: EvalConfig, cache: Path) -> list[Example]:
    if split.startswith("bfcl"):
        subset: Literal["dev", "full"] = "dev" if split == "bfcl_dev" else "full"
        return [item.example for item in load_bfcl(cfg.bfcl, subset)]
    file = cfg.data.dev if split == "dev" else cfg.data.test
    return read_jsonl(fetch(file, cache))


def data_fingerprint(split: SplitName, cfg: EvalConfig, cache: Path) -> dict[str, str]:
    """Which exact data a run used, so scoring on the Mac can refuse a mismatch."""
    if split.startswith("bfcl"):
        return {
            "data_source": f"bfcl-eval {cfg.bfcl.version}",
            "data_sha256": cfg.bfcl.wheel_sha256,
        }
    file = cfg.data.dev if split == "dev" else cfg.data.test
    return {"data_revision": file.revision, "data_sha256": sha256_of(fetch(file, cache))}


def _library_versions() -> dict[str, str | None]:
    import importlib.metadata

    versions: dict[str, str | None] = {}
    for lib in LIBRARIES:
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = None
    return versions


def _run_info(
    cfg: EvalConfig,
    name: str,
    spec: ModelSpec,
    split: SplitName,
    smoke: bool,
    git_commit: str,
    hardware: str,
    extra: dict[str, Any],
) -> RunInfo:
    return RunInfo.model_validate(
        {
            "model": name,
            "split": split,
            "git_commit": git_commit,
            "date": dt.date.today().isoformat(),
            "smoke": smoke,
            "hardware": hardware,
            "model_repo": spec.repo_id,
            "model_revision": spec.revision,
            "load_in_4bit": spec.load_in_4bit,
            "max_seq_length": spec.max_seq_length,
            "template_kwargs": spec.template_kwargs,
            "prompt_version": PROMPT_VERSION,
            "do_sample": False,
            "max_new_tokens": cfg.generation.max_new_tokens,
            "batch_size": cfg.generation.batch_size,
            "latency_mode": "batched (batch time / batch size)",
            "libraries": _library_versions(),
            **extra,
        }
    )


class HeldOutSplitError(ValueError):
    """Test and full BFCL are run only at the baseline (M5) and final (M12) evaluations."""


def run_spec_splits(
    cfg: EvalConfig,
    name: str,
    spec: ModelSpec,
    splits: list[SplitName],
    smoke: bool,
    git_commit: str,
    hardware: str,
    out_root: Path = Path("/kaggle/working/outputs"),
    allow_test: bool = False,
) -> list[Path]:
    """Load the model once, then generate predictions for each split; return run folders.

    ``allow_test`` must be set explicitly to touch the test split or full BFCL, which
    only the baseline and final evaluation notebooks do.
    """
    held_out = HELD_OUT_SPLITS.intersection(splits)
    if held_out and not allow_test:
        raise HeldOutSplitError(f"{sorted(held_out)} need allow_test=True (M5 and M12 only)")
    render, generate_batch, model_info = load_generator(spec, cfg.generation)
    cache = out_root.parent / "data"
    run_dirs = []
    for split in splits:
        examples = load_examples(split, cfg, cache)
        if smoke:
            examples = examples[: cfg.generation.smoke_examples]
        preds = generate_predictions(examples, render, generate_batch, cfg.generation.batch_size)
        extra = {**model_info, **data_fingerprint(split, cfg, cache)}
        info = _run_info(cfg, name, spec, split, smoke, git_commit, hardware, extra)
        folder = out_root / f"{name}-{split}{'-smoke' if smoke else ''}"
        run_dirs.append(write_run(folder, info, preds))
        logger.info("%s on %s: %d predictions -> %s", name, split, len(preds), folder)
    return run_dirs


def run_spec(
    cfg: EvalConfig,
    name: str,
    spec: ModelSpec,
    split: SplitName,
    smoke: bool,
    git_commit: str,
    hardware: str,
    out_root: Path = Path("/kaggle/working/outputs"),
) -> Path:
    """Generate predictions with any model spec (e.g. a freshly trained local adapter)."""
    return run_spec_splits(cfg, name, spec, [split], smoke, git_commit, hardware, out_root)[0]


def run(
    config_path: str | Path,
    model: str,
    splits: list[SplitName],
    smoke: bool,
    git_commit: str,
    hardware: str,
    out_root: Path = Path("/kaggle/working/outputs"),
    allow_test: bool = False,
) -> list[Path]:
    """Generate predictions for one configured model on several splits (loaded once)."""
    cfg = load_config(config_path, EvalConfig)
    spec = cfg.models[model]
    return run_spec_splits(
        cfg, model, spec, splits, smoke, git_commit, hardware, out_root, allow_test
    )


def _hub_user() -> str:
    from huggingface_hub import HfApi

    return str(HfApi().whoami()["name"])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--model", required=True, help="a model name from the config")
    parser.add_argument(
        "--splits", nargs="+", required=True, choices=["dev", "test", "bfcl_dev", "bfcl_full"]
    )
    parser.add_argument("--commit", required=True, help="the toolsense git commit")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-test", action="store_true", help="M5 and M12 only")
    parser.add_argument("--hardware", default="Kaggle T4 (1 GPU)")
    parser.add_argument("--out-root", type=Path, default=Path("/kaggle/working/outputs"))
    parser.add_argument(
        "--adapter-dir", type=Path, help="evaluate a local adapter folder under --model's name"
    )
    parser.add_argument(
        "--adapter-repo",
        help="evaluate a Hub adapter (owner/name) under --model's name; needs --adapter-revision",
    )
    parser.add_argument("--adapter-revision", help="the pinned commit of --adapter-repo")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if (args.adapter_repo is None) != (args.adapter_revision is None):
        parser.error("--adapter-repo and --adapter-revision go together")
    owner = (
        args.adapter_repo.split("/")[0] if args.adapter_repo and "/" in args.adapter_repo else None
    )
    if owner is not None and owner != _hub_user():  # only the name is kept; the owner is re-added
        parser.error("--adapter-repo must be one of your own repos (owner/name)")
    import unsloth  # noqa: F401  (first, so its patches apply before transformers loads)

    cfg = load_config(args.config, EvalConfig)
    if args.adapter_repo is not None:
        # Loaded from the Hub, not the training session's folder (D-038).
        # Repo name only: the owner is added back at load time and never written to results.
        spec = ModelSpec(
            repo_id=args.adapter_repo.rsplit("/", 1)[-1],
            revision=args.adapter_revision,
            adapter=True,
            load_in_4bit=True,
            max_seq_length=2048,
        )
    elif args.adapter_dir is not None:
        spec = ModelSpec(
            repo_id=str(args.adapter_dir), revision="main", load_in_4bit=True, max_seq_length=2048
        )
    else:
        spec = cfg.models[args.model]
    dirs = run_spec_splits(
        cfg,
        args.model,
        spec,
        args.splits,
        args.smoke,
        args.commit,
        args.hardware,
        args.out_root,
        args.allow_test,
    )
    for d in dirs:
        print(d)


if __name__ == "__main__":
    main()

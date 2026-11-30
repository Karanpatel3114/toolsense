"""DPO training on the SFT model's mistakes (M10.3, on Kaggle)::

    !python -m toolsense.dpo.train --config configs/dpo.yaml --commit $COMMIT [--smoke]

The policy starts as the shipped SFT adapter and is trained with DPO. Given a PeftModel, TRL
copies the starting adapter into a frozen "ref" adapter and uses it for the reference pass,
so DPO measures change relative to SFT rather than to the base model. Plain transformers +
PEFT + bitsandbytes (4-bit NF4 base, fp16 compute on one T4). Checkpoints
go to a private Hub repo so a stopped session resumes; the final adapter is pushed there too.
"""

import argparse
import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from toolsense.config import load_config
from toolsense.dpo.config import DPOConfig
from toolsense.eval_config import EvalConfig
from toolsense.hub import fetch, owner_repo
from toolsense.train.sft import RUN_META, checkpoint_step, checkpoint_to_resume

logger = logging.getLogger(__name__)


def read_pairs(path: Path) -> list[dict[str, Any]]:
    """Pairs as TRL wants them: conversational prompt, chosen and rejected."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        rows.append({k: pair[k] for k in ("prompt", "chosen", "rejected")})
    return rows


def total_steps(pairs: int, batch: int, accumulation: int, epochs: float) -> int:
    return max(1, math.ceil(epochs * pairs / (batch * accumulation)))


def fingerprint(cfg: DPOConfig, smoke: bool) -> dict[str, Any]:
    digest = hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()
    return {"run_name": cfg.run_name, "smoke": smoke, "config_sha256": digest}


def run(config_path: str | Path, smoke: bool, git_commit: str) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig as TRLDPOConfig
    from trl import DPOTrainer

    cfg = load_config(config_path, DPOConfig)
    ecfg = load_config(cfg.eval_config, EvalConfig)
    t = cfg.training
    sft, base = ecfg.models[cfg.sft_model], ecfg.models["phi4mini_base"]
    pairs = read_pairs(fetch(cfg.pairs, Path("/kaggle/working/data")))
    if smoke:
        pairs = pairs[: t.smoke_pairs]
    steps = (
        t.smoke_steps
        if smoke
        else total_steps(
            len(pairs), t.per_device_batch_size, t.gradient_accumulation_steps, t.epochs
        )
    )
    suffix = "-smoke" if smoke else ""
    repo = owner_repo(f"{cfg.adapter_repo_prefix}-{cfg.run_name}{suffix}")
    output_dir = cfg.output_dir / (cfg.run_name + suffix)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = fingerprint(cfg, smoke)
    resume = None
    if not smoke:
        resume = checkpoint_to_resume(
            output_dir, repo, cfg.output_dir / f"{cfg.run_name}-resume", meta
        )
    (output_dir / RUN_META).write_text(json.dumps(meta))

    sft_repo = owner_repo(sft.repo_id)
    # The SFT adapter's own tokenizer files, so DPO and the eval use SFT's exact template.
    tokenizer = AutoTokenizer.from_pretrained(sft_repo, revision=sft.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base.repo_id,
        revision=base.revision,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        ),
        dtype=torch.float16,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(
        model, sft_repo, revision=sft.revision, adapter_name="default", is_trainable=True
    )

    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)
    args = TRLDPOConfig(
        output_dir=str(output_dir),
        beta=t.beta,
        learning_rate=t.learning_rate,
        max_steps=steps,
        per_device_train_batch_size=t.per_device_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        max_length=t.max_length,
        warmup_steps=math.ceil(t.warmup_ratio * steps),
        lr_scheduler_type="linear",
        logging_steps=min(t.logging_steps, steps),
        save_steps=min(t.save_steps, steps),
        save_total_limit=2,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        seed=t.seed,
        report_to="wandb" if use_wandb else "none",
        run_name=f"{cfg.run_name}-{git_commit[:7]}{suffix}",
        push_to_hub=True,
        hub_model_id=repo,
        hub_strategy="checkpoint",
        hub_private_repo=True,
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(pairs),
        processing_class=tokenizer,
    )
    # TRL casts trainable LoRA weights on 4-bit models to bf16, where updates at lr 5e-6
    # mostly round away; keep them in fp32.
    for param in trainer.model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    if resume is not None:
        # Checkpoints keep "ref" in a subfolder, so the Trainer would reload only that one;
        # restore the trained "default" adapter from the checkpoint's root explicitly.
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        state = load_file(str(Path(resume) / "adapter_model.safetensors"))
        set_peft_model_state_dict(trainer.model, state, adapter_name="default")
    start = time.time()
    try:
        stats = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    finally:
        if use_wandb:
            import wandb

            wandb.finish()
    logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    model.delete_adapter("ref")  # TRL's frozen reference copy; ship only the trained adapter
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    finish_push = getattr(trainer, "_finish_current_push", None)
    if callable(finish_push):
        finish_push()
    model.push_to_hub(repo, private=True, commit_message=f"{cfg.run_name} @ {git_commit[:7]}")
    tokenizer.push_to_hub(repo, private=True)  # the evaluation loads it from this repo
    from huggingface_hub import HfApi

    hub_revision = HfApi().model_info(repo).sha  # the evaluation loads exactly this (D-038)
    return {
        "run_name": cfg.run_name,
        "smoke": smoke,
        "pairs": len(pairs),
        "steps": steps,
        "resumed_from_step": checkpoint_step(resume) if resume else None,
        "train_loss": stats.training_loss,
        "last_logs": logs[-3:],
        "minutes": round((time.time() - start) / 60, 1),
        "adapter_dir": str(adapter_dir),
        "hub_repo": repo,
        "hub_revision": hub_revision,
        "git_commit": git_commit,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dpo.yaml")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--summary", type=Path, default=Path("/kaggle/working/outputs/dpo_train.json")
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    # One GPU: with both T4s visible, the Trainer would double the batch (Unsloth limited
    # itself to one GPU, plain transformers doesn't).
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    summary = run(args.config, args.smoke, args.commit)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()

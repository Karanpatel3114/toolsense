"""QLoRA supervised fine-tuning with Unsloth on a Kaggle T4 (never on the Mac).

Called from a notebook::

    from toolsense.train.sft import run
    summary = run("configs/train_sft.yaml", smoke=SMOKE, git_commit=COMMIT)

Smoke mode trains on ``smoke.examples`` examples for ``smoke.max_steps`` steps. Full mode
checkpoints every ``save_steps`` to ``output_dir`` and resumes from the latest checkpoint
if one exists. The adapter is pushed to a private Hub repo. Heavy libraries are imported
inside the functions so the package stays importable on the Mac.
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from toolsense.config import load_config
from toolsense.data.build import read_jsonl
from toolsense.hub import fetch, owner_repo
from toolsense.train.config import TrainConfig, adapter_repo_name
from toolsense.train.data import sft_texts, smoke_subset

logger = logging.getLogger(__name__)


def load_model(cfg: TrainConfig) -> tuple[Any, Any]:
    """Load the 4-bit base model with Unsloth and attach LoRA adapters."""
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.base_model.repo_id,
        revision=cfg.base_model.revision,
        # Load Microsoft's pinned revision, not Unsloth's pre-quantized mirror (which
        # would silently drop the revision pin); it is quantized to 4-bit on load.
        use_exact_model_name=True,
        max_seq_length=cfg.base_model.max_seq_length,
        load_in_4bit=cfg.base_model.load_in_4bit,
        dtype=None,  # Unsloth picks fp16 on a T4 (no bf16 support)
    )
    linear_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    missing = [m for m in cfg.lora.target_modules if m not in linear_names]
    if missing:
        raise ValueError(f"LoRA target modules {missing} not found in the model")
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg.training.seed,
    )
    return model, tokenizer


def latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return checkpoints[-1] if checkpoints else None


def checkpoint_step(checkpoint: Path) -> int:
    """The training step a checkpoint was saved at (from the Trainer's state file)."""
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    return int(state["global_step"])


RUN_META = "toolsense_run.json"


class StaleCheckpointError(RuntimeError):
    """A checkpoint exists but was made by a different configuration."""


def run_fingerprint(cfg: TrainConfig, smoke: bool) -> dict[str, Any]:
    """What a checkpoint must match to be resumed: the exact config and mode."""
    config_json = cfg.model_dump_json()
    return {
        "run_name": cfg.run_name,
        "smoke": smoke,
        "config_sha256": hashlib.sha256(config_json.encode()).hexdigest(),
    }


def _check_meta(meta_file: Path, fingerprint: dict[str, Any]) -> None:
    found = json.loads(meta_file.read_text()) if meta_file.is_file() else None
    if found != fingerprint:
        raise StaleCheckpointError(
            f"checkpoint at {meta_file.parent} was made by a different run or config "
            f"({found} vs {fingerprint}); delete it or change run_name to start fresh"
        )


def checkpoint_to_resume(
    output_dir: Path, repo: str | None, resume_dir: Path, fingerprint: dict[str, Any]
) -> Path | None:
    """The newest local checkpoint, else the Hub's last one; both must match the fingerprint.

    The Hub copy is downloaded to ``resume_dir`` (outside ``output_dir``) so the Trainer
    doesn't upload the stale copy again next to new checkpoints.
    """
    local = latest_checkpoint(output_dir)
    if local is not None:
        _check_meta(output_dir / RUN_META, fingerprint)
        return local
    if repo is None:
        return None
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        path = Path(
            snapshot_download(
                repo, allow_patterns=["last-checkpoint/*", RUN_META], local_dir=resume_dir
            )
        )
    except RepositoryNotFoundError:
        return None
    candidate = path / "last-checkpoint"
    if not (candidate / "trainer_state.json").is_file():
        return None
    _check_meta(path / RUN_META, fingerprint)
    return candidate


def _wandb_config_callback(cfg: TrainConfig, git_commit: str) -> Any:
    """Log the full config and commit when training starts, so a crashed run keeps them."""
    from transformers import TrainerCallback

    class LogConfig(TrainerCallback):  # type: ignore[misc]
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            import wandb

            if wandb.run is not None:
                wandb.config.update(
                    {"toolsense": cfg.model_dump(mode="json"), "git_commit": git_commit},
                    allow_val_change=True,
                )

    return LogConfig()


def run(config_path: str | Path, smoke: bool, git_commit: str) -> dict[str, Any]:
    """Train, save and push the adapter; return a summary for the notebook to print."""
    import unsloth  # noqa: F401  (must come before trl/transformers so its patches apply)
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    cfg = load_config(config_path, TrainConfig)
    t = cfg.training
    examples = read_jsonl(fetch(cfg.train_data, Path("/kaggle/working/data")))
    max_steps = t.max_steps
    if cfg.train_subset is not None:  # same seeded sample per run (smoke then samples from it)
        examples = smoke_subset(examples, cfg.train_subset, t.seed)
    if smoke:
        examples = smoke_subset(examples, cfg.smoke.examples, t.seed)
        max_steps = cfg.smoke.max_steps
    model, tokenizer = load_model(cfg)
    dataset = Dataset.from_list(sft_texts(examples, tokenizer))
    # Smoke runs exercise every full-mode step (Hub checkpoint push, final push, W&B) against
    # a separate "-smoke" repo and folder, and never resume, so they can't mix with full runs.
    suffix = "-smoke" if smoke else ""
    repo = owner_repo(adapter_repo_name(cfg) + suffix)
    output_dir = cfg.output_dir / (cfg.run_name + suffix)
    save_steps = cfg.smoke.save_steps if smoke else t.save_steps
    fingerprint = run_fingerprint(cfg, smoke)
    output_dir.mkdir(parents=True, exist_ok=True)
    resume = None
    if not smoke:
        resume = checkpoint_to_resume(
            output_dir, repo, cfg.output_dir / f"{cfg.run_name}-resume", fingerprint
        )
    (output_dir / RUN_META).write_text(json.dumps(fingerprint))  # pushed with checkpoints
    use_wandb = bool(os.environ.get("WANDB_API_KEY"))
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)
        if cfg.wandb_group:
            os.environ["WANDB_RUN_GROUP"] = cfg.wandb_group
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=str(output_dir),
            dataset_text_field="text",
            max_length=cfg.base_model.max_seq_length,
            packing=False,
            per_device_train_batch_size=t.per_device_batch_size,
            gradient_accumulation_steps=t.gradient_accumulation_steps,
            learning_rate=t.learning_rate,
            max_steps=max_steps,
            warmup_steps=min(t.warmup_steps, max_steps // 2),
            weight_decay=t.weight_decay,
            lr_scheduler_type=t.lr_scheduler,
            logging_steps=min(t.logging_steps, max_steps),
            save_steps=save_steps,
            save_total_limit=t.save_total_limit,
            fp16=True,
            bf16=False,
            optim="adamw_8bit",
            seed=t.seed,
            report_to="wandb" if use_wandb else "none",
            run_name=f"{cfg.run_name}-{git_commit[:7]}{suffix}",
            # Each checkpoint goes to the private repo, so a stopped session resumes.
            push_to_hub=True,
            hub_model_id=repo,
            hub_strategy="checkpoint",
            hub_private_repo=True,
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=cfg.chat_markers.instruction_part,
        response_part=cfg.chat_markers.response_part,
    )
    if use_wandb:
        trainer.add_callback(_wandb_config_callback(cfg, git_commit))
    start = time.time()
    try:
        stats = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    finally:
        if use_wandb:
            import wandb

            wandb.finish()  # so the next run in this session starts its own W&B run
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    finish_push = getattr(trainer, "_finish_current_push", None)  # a private Trainer API
    if callable(finish_push):
        finish_push()  # let the last checkpoint upload finish before the final push
    else:
        logger.warning("Trainer has no _finish_current_push; the final push may overlap")
    model.push_to_hub(repo, private=True, commit_message=f"{cfg.run_name} @ {git_commit[:7]}")
    tokenizer.push_to_hub(repo, private=True)
    return {
        "run_name": cfg.run_name,
        "smoke": smoke,
        "examples": len(examples),
        "steps": max_steps,
        "resumed_from": str(resume) if resume else None,
        "resumed_from_step": checkpoint_step(resume) if resume else None,
        "train_loss": stats.training_loss,
        "minutes": round((time.time() - start) / 60, 1),
        "adapter_dir": str(adapter_dir),
        "hub_repo": repo,
        "git_commit": git_commit,
    }

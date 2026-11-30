"""Pydantic model for configs/train_sft.yaml."""

from pathlib import Path

from pydantic import Field

from toolsense.config import StrictModel
from toolsense.hub import HubFile


class BaseModelConfig(StrictModel):
    repo_id: str
    revision: str
    max_seq_length: int = Field(gt=0)
    load_in_4bit: bool


class LoraConfig(StrictModel):
    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    target_modules: list[str]


class TrainingConfig(StrictModel):
    learning_rate: float = Field(gt=0)
    max_steps: int = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    weight_decay: float = Field(ge=0)
    lr_scheduler: str
    logging_steps: int = Field(gt=0)
    save_steps: int = Field(gt=0)
    save_total_limit: int = Field(gt=0)
    seed: int


class ChatMarkers(StrictModel):
    """Template text that starts the user and assistant turns, to train on answers only."""

    instruction_part: str
    response_part: str


class SmokeConfig(StrictModel):
    examples: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    save_steps: int = Field(gt=0)  # small, so smoke exercises the checkpoint push


class TrainConfig(StrictModel):
    run_name: str
    base_model: BaseModelConfig
    lora: LoraConfig
    training: TrainingConfig
    chat_markers: ChatMarkers
    train_data: HubFile
    output_dir: Path
    adapter_repo_prefix: str  # private Hub repo is <owner>/<prefix>-<run_name>, one per run
    wandb_project: str
    smoke: SmokeConfig
    # Optional: train on a fixed seeded subset (the M9 rank study), and group W&B runs.
    train_subset: int | None = Field(default=None, gt=0)
    wandb_group: str | None = None


def adapter_repo_name(cfg: TrainConfig) -> str:
    """One private repo per run, so the plain and augmented runs never share checkpoints."""
    return f"{cfg.adapter_repo_prefix}-{cfg.run_name}"

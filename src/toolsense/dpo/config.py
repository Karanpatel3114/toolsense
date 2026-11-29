"""Pydantic model for configs/dpo.yaml."""

from pathlib import Path

from pydantic import Field

from toolsense.config import StrictModel
from toolsense.hub import HubFile


class CollectConfig(StrictModel):
    examples: int = Field(gt=0)  # train prompts the SFT model answers
    smoke_examples: int = Field(gt=0)
    seed: int


class DPOTrainingConfig(StrictModel):
    beta: float = Field(gt=0)
    learning_rate: float = Field(gt=0)
    epochs: float = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    max_length: int = Field(gt=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    logging_steps: int = Field(gt=0)
    save_steps: int = Field(gt=0)
    seed: int
    smoke_pairs: int = Field(gt=0)
    smoke_steps: int = Field(gt=0)


class DPOConfig(StrictModel):
    eval_config: Path
    sft_model: str  # the SFT adapter's name in eval.yaml (pinned repo and revision)
    train_data: HubFile  # prompts come from the plain training set
    pairs: HubFile  # chosen/rejected pairs built on the Mac, in the private dataset
    collect: CollectConfig
    training: DPOTrainingConfig
    run_name: str
    adapter_repo_prefix: str
    output_dir: Path
    wandb_project: str

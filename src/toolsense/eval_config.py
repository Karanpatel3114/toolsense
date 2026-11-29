"""Pydantic model for configs/eval.yaml, shared by evaluate, generate and golden."""

from pathlib import Path
from typing import Any

from pydantic import Field

from toolsense.bfcl import BfclConfig
from toolsense.config import StrictModel
from toolsense.golden import GoldenConfig
from toolsense.hub import HubFile
from toolsense.metrics import BootstrapConfig


class ModelSpec(StrictModel):
    repo_id: str  # a public base model, or the name of a private adapter repo (see adapter)
    revision: str
    adapter: bool = False  # True: repo_id is a private adapter repo under the owner's account
    load_in_4bit: bool
    max_seq_length: int = Field(gt=0)
    template_kwargs: dict[str, Any] = Field(default_factory=dict)


class GenerationConfig(StrictModel):
    max_new_tokens: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    smoke_examples: int = Field(gt=0)


class EvalData(StrictModel):
    dev: HubFile
    test: HubFile


class EvalConfig(StrictModel):
    bootstrap: BootstrapConfig
    bfcl: BfclConfig
    splits_dir: Path
    results_dir: Path
    golden: GoldenConfig
    generation: GenerationConfig
    models: dict[str, ModelSpec]
    data: EvalData
    results_repo: str  # private Hub dataset that notebooks upload their outputs to

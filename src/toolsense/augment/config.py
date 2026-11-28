"""Pydantic model for configs/augment.yaml."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from toolsense.config import StrictModel


class SchemaPerturbationConfig(StrictModel):
    rename_function_prob: float = Field(ge=0, le=1)
    rename_param_prob: float = Field(ge=0, le=1)
    reword_description_prob: float = Field(ge=0, le=1)
    synonym_prob: float = Field(ge=0, le=1)
    suffix_prob: float = Field(ge=0, le=1)


class DistractorConfig(StrictModel):
    min_added: int = Field(ge=1)
    max_added: int = Field(ge=1)
    max_description_overlap: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _min_le_max(self) -> "DistractorConfig":
        if self.min_added > self.max_added:
            raise ValueError("min_added must be <= max_added")
        return self


class ValueSwapConfig(StrictModel):
    number_min_scale: float = Field(gt=0)
    number_max_scale: float = Field(gt=0)
    max_date_shift_days: int = Field(ge=1)


class RefusalConfig(StrictModel):
    min_tools: int = Field(ge=1)
    max_tools: int = Field(ge=1)
    max_description_overlap: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _min_le_max(self) -> "RefusalConfig":
        if self.min_tools > self.max_tools:
            raise ValueError("min_tools must be <= max_tools")
        return self


AugmentationName = Literal["schema", "distractor", "values", "refusal"]


class MixConfig(StrictModel):
    augmented_fraction: float = Field(ge=0, le=1)
    weights: dict[AugmentationName, float]

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "MixConfig":
        if abs(sum(self.weights.values()) - 1) > 1e-6 or min(self.weights.values()) < 0:
            raise ValueError("mix weights must be non-negative and sum to 1")
        return self


class AugmentConfig(StrictModel):
    seed: int
    schema_perturbation: SchemaPerturbationConfig
    distractors: DistractorConfig
    value_swap: ValueSwapConfig
    refusals: RefusalConfig
    train_path: Path
    out_dir: Path
    data_config: Path
    mix: MixConfig

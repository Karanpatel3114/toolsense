"""Pydantic model for configs/augment.yaml."""

from pydantic import Field

from toolsense.config import StrictModel


class SchemaPerturbationConfig(StrictModel):
    rename_function_prob: float = Field(ge=0, le=1)
    rename_param_prob: float = Field(ge=0, le=1)
    reword_description_prob: float = Field(ge=0, le=1)


class AugmentConfig(StrictModel):
    seed: int
    schema_perturbation: SchemaPerturbationConfig

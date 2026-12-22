"""Pure-Python prediction core of Home Return Predictor (no Home Assistant imports)."""

from __future__ import annotations

from .base import (
    AbsenceEpisode,
    ModelConfig,
    ModelInput,
    PositionFix,
    Prediction,
    PresenceTransition,
    ReturnModel,
)
from .bayes_model import KernelBayesReturnModel
from .evidence import haversine_m
from .maturity import MaturityReport
from .model import PersonModel


def create_model(config: ModelConfig | None = None) -> PersonModel:
    """Factory used by the integration: the per-person model."""
    return PersonModel(config or ModelConfig())


__all__ = [
    "AbsenceEpisode",
    "KernelBayesReturnModel",
    "MaturityReport",
    "ModelConfig",
    "ModelInput",
    "PersonModel",
    "PositionFix",
    "Prediction",
    "PresenceTransition",
    "ReturnModel",
    "create_model",
    "haversine_m",
]

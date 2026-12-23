"""Pure-Python prediction core of Homeward (no Home Assistant imports)."""

from __future__ import annotations

from .base import (
    AbsenceEpisode,
    ModelConfig,
    ModelInput,
    PositionFix,
    Prediction,
    PresenceTransition,
)
from .evidence import haversine_m
from .maturity import MaturityReport
from .model import PersonModel


def create_model(config: ModelConfig | None = None) -> PersonModel:
    """Factory used by the integration: the per-person model."""
    return PersonModel(config or ModelConfig())


__all__ = [
    "AbsenceEpisode",
    "MaturityReport",
    "ModelConfig",
    "ModelInput",
    "PersonModel",
    "PositionFix",
    "Prediction",
    "PresenceTransition",
    "create_model",
    "haversine_m",
]

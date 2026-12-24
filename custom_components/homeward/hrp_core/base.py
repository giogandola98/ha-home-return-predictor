"""Model contract shared by the Home Assistant glue and any model implementation.

This module (and the whole ``hrp_core`` package) must never import Home Assistant:
it is pure standard-library Python so it can be unit tested and simulated alone.
Only relative imports are allowed inside ``hrp_core``.

All datetimes are timezone-aware. Implementations must treat "local time of day"
(used for departure-hour similarity) via ``dt.astimezone(tz)`` where ``tz`` is the
model's configured timezone (see ``ModelConfig.timezone``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Tunable parameters (mirrors the integration options flow)."""

    horizon_minutes: float = 90.0
    half_life_days: float = 28.0
    timezone: tzinfo | None = None  # None -> use each datetime's own tzinfo
    min_absence_minutes: float = 10.0
    trip_absence_hours: float = 36.0
    # Half-life of the short-memory experts, in observed days (spec §4.10 Advanced);
    # ``half_life_days`` above is retired (0.6.0) and shapes nothing.
    short_memory_half_life_days: float = 30.0
    max_fix_accuracy_m: float = 250.0
    regression_window_minutes: float = 10.0


@dataclass(frozen=True)
class PresenceTransition:
    """A change of the person's home/away state."""

    ts: datetime
    is_home: bool


@dataclass(frozen=True)
class PositionFix:
    """A GPS fix already converted to distance from the home zone.

    ``latitude``/``longitude`` exist at runtime only (the house co-location test,
    ``house.colocated_pairs``): they are never stored, never part of a diagnostic and
    kept out of ``repr`` (so out of any log line) and of equality.
    """

    ts: datetime
    distance_m: float
    accuracy_m: float | None = None
    latitude: float | None = field(default=None, repr=False, compare=False)
    longitude: float | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class AbsenceEpisode:
    """One completed absence from home."""

    left_at: datetime
    returned_at: datetime
    weekday: int  # 0 = Monday, in model timezone, of left_at
    is_holiday: bool = False

    @property
    def duration_minutes(self) -> float:
        return (self.returned_at - self.left_at).total_seconds() / 60.0


@dataclass(frozen=True)
class ModelInput:
    """Everything the model needs to make one prediction."""

    now: datetime
    is_home: bool
    left_at: datetime | None  # start of current absence; None if unknown / at home
    is_holiday: bool = False
    fixes: Sequence[PositionFix] = ()  # recent fixes, oldest first
    # last known fix, kept even when older than the GPS window (used for physical feasibility)
    last_fix: PositionFix | None = None


@dataclass
class Prediction:
    """Output of ``PersonModel.predict``. Pure data, no side effects."""

    probability: float  # P(return within horizon) = F(horizon), 0..1 (1.0 when at home)
    prior_probability: float | None  # the habits alone, F_habit(horizon)
    likelihood_ratio: float  # GPS evidence LR (1.0 = neutral)
    eta: datetime | None  # median of the served distribution
    eta_habit: datetime | None
    eta_position: datetime | None
    approach_speed_kmh: float | None  # >0 approaching, <0 moving away
    approach_class: str | None
    distance_m: float | None
    is_home: bool
    prior_effective_samples: float = 0.0
    # Calibration key of the GPS evidence (motion class or "silent", "_near" home).
    evidence_key: str | None = None
    reason: dict[str, Any] = field(default_factory=dict)  # machine-readable parts
    # The served distribution of the minutes until the arrival while away
    # (``survival.ArrivalDistribution``): ``probability == distribution.cdf(horizon)``.
    distribution: Any = None

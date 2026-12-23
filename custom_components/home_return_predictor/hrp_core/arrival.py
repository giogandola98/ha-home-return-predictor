"""Compatibility re-export: the arrival distribution lives in :mod:`.survival` since v1.

Removed with the legacy model in Task 13.
"""

from __future__ import annotations

from .survival import (
    CDF_POINTS,
    GRID,
    MAX_MINUTES,
    QUANTILES,
    ArrivalDistribution,
    arrival_tod_density,
    at,
    day_hazard,
    first_arrival,
    habit_arrival,
    target_day_hazard,
    with_evidence,
)

__all__ = [
    "CDF_POINTS",
    "GRID",
    "MAX_MINUTES",
    "QUANTILES",
    "ArrivalDistribution",
    "arrival_tod_density",
    "at",
    "day_hazard",
    "first_arrival",
    "habit_arrival",
    "target_day_hazard",
    "with_evidence",
]

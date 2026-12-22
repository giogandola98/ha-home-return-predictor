"""Shared value types of the v1 core (standard library only)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

EpisodeKind = Literal["e", "t", "x"]  # routine, trip, excluded by the user
DayType = Literal["w", "r"]  # work, rest
EpisodeSource = Literal["m", "r", "l"]  # migrated, recorder, live

KINDS = "etx"
DAY_TYPES = "wr"
SOURCES = "mrl"  # ascending precedence: live beats recorder beats migrated


def to_utc_seconds(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    # Whole seconds: the stored columns are integer epoch seconds.
    return value.astimezone(UTC).replace(microsecond=0)


@dataclass(frozen=True, slots=True)
class Episode:
    """One closed absence. Datetimes are normalised to UTC, whole seconds."""

    left_at: datetime
    returned_at: datetime
    kind: EpisodeKind
    day_type: DayType
    source: EpisodeSource

    def __post_init__(self) -> None:
        object.__setattr__(self, "left_at", to_utc_seconds(self.left_at, "left_at"))
        object.__setattr__(self, "returned_at", to_utc_seconds(self.returned_at, "returned_at"))
        if self.returned_at < self.left_at:
            raise ValueError("returned_at is before left_at")
        if self.kind not in KINDS:
            raise ValueError(f"invalid kind {self.kind!r}")
        if self.day_type not in DAY_TYPES:
            raise ValueError(f"invalid day_type {self.day_type!r}")
        if self.source not in SOURCES:
            raise ValueError(f"invalid source {self.source!r}")

    @property
    def duration(self) -> timedelta:
        return self.returned_at - self.left_at

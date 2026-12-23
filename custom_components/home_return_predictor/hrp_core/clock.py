"""Evidence clock: age measured in observed days instead of calendar days.

An observed day is a local date (in the given timezone) on which at least one
non-trip absence episode departs. Days without observations (holidays, outages,
long trips) therefore do not age the evidence.

Episodes must be timezone-aware (``left_at`` is converted to the given tz). Trips are
matched against the episodes by value (dataclass equality), not by identity.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from datetime import date, tzinfo

from .base import AbsenceEpisode
from .types import Episode

_Departure = AbsenceEpisode | Episode  # anything with an aware ``left_at``


def _local_date(episode: _Departure, tz: tzinfo) -> date:
    return episode.left_at.astimezone(tz).date()


def observed_days(
    episodes: Sequence[_Departure],
    tz: tzinfo,
    trips: Iterable[_Departure] = (),
) -> list[date]:
    """Sorted distinct local dates with at least one non-trip departure."""
    skip = set(trips)
    return sorted({_local_date(e, tz) for e in episodes if e not in skip})


class EvidenceClock:
    """Maps an episode index to its age in observed days."""

    def __init__(
        self,
        episodes: Sequence[_Departure],
        tz: tzinfo,
        trips: Iterable[_Departure] = (),
    ) -> None:
        self._dates = [_local_date(e, tz) for e in episodes]
        self._days = observed_days(episodes, tz, trips)

    @property
    def days(self) -> tuple[date, ...]:
        """The observed days, sorted."""
        return tuple(self._days)

    def age_days(self, index: int) -> float:
        """Observed days strictly after the day of ``episodes[index]``."""
        day = self._dates[index]
        return float(len(self._days) - bisect_right(self._days, day))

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


def _local_date(episode: AbsenceEpisode, tz: tzinfo) -> date:
    return episode.left_at.astimezone(tz).date()


def observed_days(
    episodes: Sequence[AbsenceEpisode],
    tz: tzinfo,
    trips: Iterable[AbsenceEpisode] = (),
) -> list[date]:
    """Sorted distinct local dates with at least one non-trip departure."""
    skip = set(trips)
    return sorted({_local_date(e, tz) for e in episodes if e not in skip})


class EvidenceClock:
    """Maps an episode index to its age in observed days."""

    def __init__(
        self,
        episodes: Sequence[AbsenceEpisode],
        tz: tzinfo,
        trips: Iterable[AbsenceEpisode] = (),
    ) -> None:
        self._dates = [_local_date(e, tz) for e in episodes]
        self._days = observed_days(episodes, tz, trips)

    def age_days(self, index: int) -> float:
        """Observed days strictly after the day of ``episodes[index]``."""
        day = self._dates[index]
        return float(len(self._days) - bisect_right(self._days, day))

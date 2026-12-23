"""Runtime part of the evaluation contract: the predictor type and the duration baseline.

``scoring`` (the per-episode score records the integration keeps) needs the same
predictor contract as the offline evaluation and the duration-only baseline that
every score is compared with; ``evaluation`` (offline: storage files, the reference
baselines, metrics) imports them from here, so the integration never imports the
evaluation module. Standard library only.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from typing import Any

from .base import AbsenceEpisode
from .episodes import minutes_between

# ``Episode`` is the stored absence for now (a dedicated episode type comes later).
Episode = AbsenceEpisode
Predictor = Callable[[Sequence[Episode], datetime, datetime], float]
"""``(history, left_at, now) -> P(return within the horizon)``.

``history`` is an immutable ``tuple`` of the absences that ended before ``left_at``,
oldest first; ``replay`` passes the same tuple object to every step of one absence,
and the baselines' caches rely on that (they are keyed on its identity).
"""

DEFAULT_HORIZON_MIN = 90.0
DEFAULT_TRIP_HOURS = 36.0


def is_trip(episode: Episode, trip_hours: float = DEFAULT_TRIP_HOURS) -> bool:
    """Trip = absence longer than ``trip_hours`` (as ``episodes.classify_episode``)."""
    return episode.duration_minutes > trip_hours * 60.0


def split_trips(
    history: Iterable[Episode], trip_hours: float = DEFAULT_TRIP_HOURS
) -> tuple[list[Episode], list[Episode]]:
    """(episodes, trips) of a history."""
    eps: list[Episode] = []
    trips: list[Episode] = []
    for e in history:
        (trips if is_trip(e, trip_hours) else eps).append(e)
    return eps, trips


def checked_probability(name: str, value: Any, now: datetime) -> float:
    """``value`` as a probability; ValueError unless it is a finite float in [0, 1]."""
    try:
        p = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"predictor {name!r} returned {value!r} at {now.isoformat()}") from err
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise ValueError(f"predictor {name!r} returned {p!r} at {now.isoformat()}, not in [0, 1]")
    return p


FALLBACK_P = 0.3  # answer when a baseline has nothing to learn from
LONG_ABSENCE_MINUTES = 12 * 60.0  # beyond this the trips join the duration pool
LONG_FALLBACK_P = 0.05
PSEUDO_WEIGHT = 1.5


class _HistoryCache:
    """Remembers what a predictor derived from the last history it was given.

    Keyed on the identity of the (immutable) history sequence plus ``extra`` values:
    ``replay`` hands the same tuple to every step of one absence. The empty history
    ``()`` is a shared singleton, so a cached value that depends on the absence must
    also key on ``left_at`` (pass it in ``extra``).
    """

    def __init__(self, build: Callable[..., Any]) -> None:
        self._build = build
        self._key: tuple[Sequence[Episode] | None, tuple[Any, ...]] = (None, ())
        self._value: Any = None

    def get(self, history: Sequence[Episode], *extra: Any) -> Any:
        if not isinstance(history, tuple):
            raise TypeError("history must be an immutable tuple (see Predictor)")
        if history is not self._key[0] or extra != self._key[1]:
            self._value = self._build(history, *extra)
            self._key = (history, extra)
        return self._value


class DurationOnly:
    """Empirical P(D <= d + H | D > d) of past durations (no time of day, no recency).

    Shrunk with ``PSEUDO_WEIGHT`` pseudo-absences towards ``FALLBACK_P``; trips join
    the pool once the current absence is longer than ``LONG_ABSENCE_MINUTES``.
    """

    def __init__(
        self, *, horizon_min: float = DEFAULT_HORIZON_MIN, trip_hours: float = DEFAULT_TRIP_HOURS
    ) -> None:
        self.horizon_min, self.trip_hours = horizon_min, trip_hours
        self._cache = _HistoryCache(self._durations)

    def _durations(self, history: Sequence[Episode]) -> tuple[list[float], list[float]]:
        eps, trips = split_trips(history, self.trip_hours)
        short = sorted(e.duration_minutes for e in eps)
        every = sorted([*short, *(t.duration_minutes for t in trips)])
        return short, every

    def __call__(self, history: Sequence[Episode], left_at: datetime, now: datetime) -> float:
        short, every = self._cache.get(history)
        return self.from_pools(short, every, left_at, now)

    def from_pools(
        self, short: Sequence[float], every: Sequence[float], left_at: datetime, now: datetime
    ) -> float:
        """The prediction from sorted duration pools (as ``_durations`` builds them).

        Lets a caller that grows the history one episode at a time keep the pools
        sorted itself (``scoring.replay_scores``) instead of re-sorting per episode.
        """
        d = max(minutes_between(left_at, now), 0.0)
        long_absence = d > LONG_ABSENCE_MINUTES
        pool = every if long_absence else short
        target = LONG_FALLBACK_P if long_absence else FALLBACK_P
        lo = bisect.bisect_right(pool, d)
        hi = bisect.bisect_right(pool, d + self.horizon_min)
        return (hi - lo + PSEUDO_WEIGHT * target) / (len(pool) - lo + PSEUDO_WEIGHT)

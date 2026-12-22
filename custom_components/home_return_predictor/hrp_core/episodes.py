"""Presence transitions -> absence episodes (with noise and trip filtering)."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from .base import AbsenceEpisode, ModelConfig, PresenceTransition
from .types import SOURCES, Episode, _utc

KIND_DROP = "drop"
KIND_TRIP = "trip"
KIND_EPISODE = "episode"
# A home stay shorter than this (driving past home, GPS jitter at the zone edge) does
# not end the absence: the absences around it are merged.
MIN_HOME_STAY_MINUTES = 5.0


def to_utc(dt: datetime) -> datetime:
    """Normalise an aware datetime to UTC (safe arithmetic across DST)."""
    return dt.astimezone(UTC)


def to_local(dt: datetime, tz: tzinfo | None) -> datetime:
    """Convert to the model timezone (or keep the datetime's own tzinfo)."""
    return dt.astimezone(tz) if tz is not None else dt


def minutes_between(start: datetime, end: datetime) -> float:
    """Elapsed real minutes from ``start`` to ``end`` (DST safe)."""
    return (to_utc(end) - to_utc(start)).total_seconds() / 60.0


def holiday_dates(holidays: Iterable[datetime | date], tz: tzinfo | None) -> set[date]:
    """Local calendar dates of the given holidays."""
    out: set[date] = set()
    for item in holidays:
        if isinstance(item, datetime):
            out.add(to_local(item, tz).date())
        else:
            out.add(item)
    return out


def make_episode(
    left_at: datetime, returned_at: datetime, tz: tzinfo | None, is_holiday: bool = False
) -> AbsenceEpisode:
    """Build an episode stored in UTC, weekday taken in the model timezone."""
    return AbsenceEpisode(
        left_at=to_utc(left_at),
        returned_at=to_utc(returned_at),
        weekday=to_local(left_at, tz).weekday(),
        is_holiday=is_holiday,
    )


def classify_episode(episode: AbsenceEpisode, config: ModelConfig) -> str:
    """Return KIND_DROP (GPS noise), KIND_TRIP (long absence) or KIND_EPISODE."""
    minutes = episode.duration_minutes
    if minutes < config.min_absence_minutes:
        return KIND_DROP
    if minutes > config.trip_absence_hours * 60.0:
        return KIND_TRIP
    return KIND_EPISODE


@dataclass
class EpisodeBuild:
    """Result of replaying a transition history."""

    episodes: list[AbsenceEpisode] = field(default_factory=list)
    trips: list[AbsenceEpisode] = field(default_factory=list)
    is_home: bool | None = None
    away_since: datetime | None = None


def build_episodes(
    transitions: Iterable[PresenceTransition],
    config: ModelConfig,
    holidays: Iterable[datetime | date] = (),
) -> EpisodeBuild:
    """Pair away -> home transitions into filtered episodes and trips."""
    hol = holiday_dates(holidays, config.timezone)
    result = EpisodeBuild()
    # Last arrival: (time, departure of the absence it closed, list it was added to).
    last: tuple[datetime, datetime, list[AbsenceEpisode] | None] | None = None
    for tr in sorted(transitions, key=lambda t: to_utc(t.ts)):
        if tr.is_home == result.is_home:
            continue  # duplicate state report
        if not tr.is_home:
            result.away_since = to_utc(tr.ts)
            if last is not None and minutes_between(last[0], tr.ts) < MIN_HOME_STAY_MINUTES:
                # Brief home blip: the previous absence goes on.
                _arrived, result.away_since, added = last
                if added is not None:
                    added.pop()
            last = None
        elif result.away_since is not None:
            left = result.away_since
            ep = make_episode(
                left, tr.ts, config.timezone, to_local(left, config.timezone).date() in hol
            )
            kind = classify_episode(ep, config)
            added = None
            if kind == KIND_EPISODE:
                added = result.episodes
            elif kind == KIND_TRIP:
                added = result.trips
            if added is not None:
                added.append(ep)
            last = (to_utc(tr.ts), left, added)
            result.away_since = None
        result.is_home = tr.is_home
    return result


# --------------------------------------------------------------------------
# Permanent episode store (v1): never pruned by age, capped by count.
# --------------------------------------------------------------------------

MAX_EPISODES = 5000
MERGE_TOLERANCE = timedelta(minutes=10)
COLUMNS_VERSION = 1
_NOT_EXCLUDED = "-"


def _epoch(value: datetime) -> int:
    return int(value.timestamp())


class EpisodeStore:
    """Episodes sorted by departure; stored as column arrays (schema v3, §4.3).

    Columns: ``l``/``r`` epoch seconds, ``k``/``dt``/``src`` one character per
    episode, plus ``v`` (format version). An excluded episode has ``k = "x"``;
    its original kind lives in the optional parallel string ``ok`` (one
    character per episode, ``"-"`` when not excluded) so ``include`` restores it.
    """

    def __init__(self, episodes: Iterable[Episode] = ()) -> None:
        self._items: list[Episode] = []
        self._orig: list[str] = []  # original kind while excluded, else "-"
        for ep in episodes:
            self.add(ep)

    # -- reading -----------------------------------------------------------
    def all(self) -> list[Episode]:
        return list(self._items)

    def routine(self) -> list[Episode]:
        return [e for e in self._items if e.kind == "e"]

    def __len__(self) -> int:
        return len(self._items)

    # -- writing -----------------------------------------------------------
    def add(self, ep: Episode) -> None:
        """Insert keeping the order by departure; drop the oldest beyond the cap."""
        self._insert(ep, "e" if ep.kind == "x" else _NOT_EXCLUDED)

    def _insert(self, ep: Episode, orig: str) -> None:
        idx = bisect_right([e.left_at for e in self._items], ep.left_at)
        self._items.insert(idx, ep)
        self._orig.insert(idx, orig)
        while len(self._items) > MAX_EPISODES:
            del self._items[0]
            del self._orig[0]

    def merge(self, eps: Iterable[Episode], tolerance: timedelta = MERGE_TOLERANCE) -> int:
        """Merge by departure within ``tolerance``; the newer source wins.

        Precedence l > r > m; on a tie the stored episode is kept. Returns the
        number of episodes added or replaced.
        """
        changed = 0
        for ep in eps:
            best: int | None = None
            best_gap: timedelta | None = None
            for i, cur in enumerate(self._items):
                gap = abs(cur.left_at - ep.left_at)
                if gap <= tolerance and (best_gap is None or gap < best_gap):
                    best, best_gap = i, gap
            if best is None:
                self.add(ep)
                changed += 1
            elif SOURCES.index(ep.source) > SOURCES.index(self._items[best].source):
                orig = self._orig[best]
                del self._items[best]
                del self._orig[best]
                if orig != _NOT_EXCLUDED:  # keep the user's exclusion
                    ep = replace(ep, kind="x")
                self._insert(ep, orig)
                changed += 1
        return changed

    def exclude(self, start: datetime, end: datetime) -> int:
        """Mark episodes departing in ``[start, end)`` as kind ``x`` (idempotent)."""
        lo, hi = _utc(start, "start"), _utc(end, "end")
        n = 0
        for i, cur in enumerate(self._items):
            if lo <= cur.left_at < hi and cur.kind != "x":
                self._orig[i] = cur.kind
                self._items[i] = replace(cur, kind="x")
                n += 1
        return n

    def include(self, start: datetime, end: datetime) -> int:
        """Restore the original kind of excluded episodes departing in ``[start, end)``."""
        lo, hi = _utc(start, "start"), _utc(end, "end")
        n = 0
        for i, cur in enumerate(self._items):
            if lo <= cur.left_at < hi and cur.kind == "x":
                orig = self._orig[i]
                self._items[i] = replace(cur, kind=orig if orig in "et" else "e")
                self._orig[i] = _NOT_EXCLUDED
                n += 1
        return n

    # -- storage -----------------------------------------------------------
    def to_columns(self) -> dict[str, Any]:
        cols: dict[str, Any] = {
            "v": COLUMNS_VERSION,
            "l": [_epoch(e.left_at) for e in self._items],
            "r": [_epoch(e.returned_at) for e in self._items],
            "k": "".join(e.kind for e in self._items),
            "dt": "".join(e.day_type for e in self._items),
            "src": "".join(e.source for e in self._items),
        }
        if any(o != _NOT_EXCLUDED for o in self._orig):
            cols["ok"] = "".join(self._orig)
        return cols

    @classmethod
    def from_columns(cls, cols: dict[str, Any]) -> EpisodeStore:
        if "v" not in cols:
            raise ValueError("episode columns: missing version key")
        if cols["v"] != COLUMNS_VERSION:
            raise ValueError(f"episode columns: unsupported version {cols['v']!r}")
        try:
            lefts, rets = cols["l"], cols["r"]
            kinds, dts, srcs = cols["k"], cols["dt"], cols["src"]
        except KeyError as err:
            raise ValueError(f"episode columns: missing {err}") from err
        n = len(lefts)
        orig = cols.get("ok", _NOT_EXCLUDED * n)
        if not (len(rets) == len(kinds) == len(dts) == len(srcs) == len(orig) == n):
            raise ValueError("episode columns: length mismatch")
        store = cls()
        for i in range(n):
            ep = Episode(
                datetime.fromtimestamp(lefts[i], UTC),
                datetime.fromtimestamp(rets[i], UTC),
                kinds[i],
                dts[i],
                srcs[i],
            )
            store._insert(ep, orig[i] if ep.kind == "x" else _NOT_EXCLUDED)
        return store

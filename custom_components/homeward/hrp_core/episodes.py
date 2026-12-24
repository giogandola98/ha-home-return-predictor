"""Presence transitions -> absence episodes (with noise and trip filtering)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from .base import AbsenceEpisode, ModelConfig, PresenceTransition
from .types import SOURCES, Episode, to_utc_seconds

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
# Rows longer than this are also tracked in a side registry, so the merge lookback
# stays this short however long the longest stored row is (exact, see _matches).
LONG_ROW = timedelta(days=1)
COLUMNS_VERSION = 1
_NOT_EXCLUDED = "-"
_ORIG_KINDS = frozenset({"e", "t", _NOT_EXCLUDED})  # valid ``ok`` elements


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
        # (left_at, returned_at) of the stored rows longer than LONG_ROW, with counts.
        self._long: Counter[tuple[datetime, datetime]] = Counter()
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
        self._place(ep, "e")

    def _place(self, ep: Episode, orig: str) -> bool:
        """Insert ``ep``; ``orig`` is the original kind if ``ep`` is excluded.

        Single place for the invariant: ``_orig`` is a kind in "et" exactly for
        excluded episodes, else "-". Returns False if the cap dropped ``ep``
        itself (it was the oldest).
        """
        orig = (orig if orig in "et" else "e") if ep.kind == "x" else _NOT_EXCLUDED
        idx = bisect_right(self._items, ep.left_at, key=lambda e: e.left_at)
        if idx == 0 and len(self._items) >= MAX_EPISODES:
            return False
        self._items.insert(idx, ep)
        self._orig.insert(idx, orig)
        if ep.duration > LONG_ROW:
            self._long[(ep.left_at, ep.returned_at)] += 1
        if len(self._items) > MAX_EPISODES:
            self._delete(0)
        return True

    def _delete(self, i: int) -> None:
        """Remove row ``i`` (the single place rows leave the store)."""
        ep = self._items.pop(i)
        del self._orig[i]
        if ep.duration > LONG_ROW:
            key = (ep.left_at, ep.returned_at)
            self._long[key] -= 1
            if self._long[key] <= 0:
                del self._long[key]

    def merge(self, eps: Iterable[Episode], tolerance: timedelta = MERGE_TOLERANCE) -> int:
        """Merge ``eps`` into the store; precedence l > r > m (``SOURCES``).

        An incoming episode *matches* a stored one when their absences overlap in
        time, or when they come from different sources and depart within
        ``tolerance`` (the same absence seen by two sources). If any match has a
        higher precedence the incoming episode is dropped; otherwise it replaces
        every match (an equal source replaces too: the newer report wins). A user's
        exclusion survives the replacement. Two same-source episodes that do not
        overlap are distinct absences, even close together.

        Returns the number of episodes added or replaced (and still stored after
        the cap); replacing a row by an identical one does not count.
        """
        changed = 0
        for ep in eps:
            rank = SOURCES.index(ep.source)
            matches = self._matches(ep, tolerance)
            if any(SOURCES.index(self._items[i].source) > rank for i in matches):
                continue
            if len(matches) == 1 and self._same(matches[0], ep):
                continue  # already stored as is
            excluded = [i for i in matches if self._items[i].kind == "x"]
            for i in sorted(matches, reverse=True):
                self._delete(i)
            if excluded and ep.kind != "x":  # the user's exclusion survives the replacement
                changed += self._place(replace(ep, kind="x"), ep.kind)
            else:
                changed += self._place(ep, "e")
        return changed

    def _same(self, i: int, ep: Episode) -> bool:
        """Whether merging ``ep`` over row ``i`` would leave the row as it is
        (an excluded row re-imported with its original kind counts as identical)."""
        cur = self._items[i]
        if cur == ep:
            return True
        return cur.kind == "x" and self._orig[i] == ep.kind and replace(ep, kind="x") == cur

    def _matches(self, ep: Episode, tolerance: timedelta) -> list[int]:
        """Indices of stored episodes ``ep`` would duplicate (see :meth:`merge`).

        Stored rows may overlap each other (``add`` and ``from_columns`` do not
        dedupe), so not only the previous row can reach into ``ep``. Rows up to
        ``LONG_ROW`` long are found by scanning from ``LONG_ROW`` before ``ep``;
        longer rows departing earlier come from the ``_long`` registry.
        """
        start = ep.left_at - max(tolerance, LONG_ROW)
        lo = bisect_left(self._items, start, key=lambda e: e.left_at)
        out: list[int] = []
        for left, ret in self._long:
            if left < start and ret > ep.left_at and left < ep.returned_at:
                j = bisect_left(self._items, left, key=lambda e: e.left_at)
                while j < lo and self._items[j].left_at == left:
                    if self._items[j].returned_at == ret:
                        out.append(j)
                    j += 1
        end = max(ep.returned_at, ep.left_at + tolerance)
        i = lo
        while i < len(self._items) and self._items[i].left_at <= end:
            cur = self._items[i]
            overlap = cur.left_at < ep.returned_at and ep.left_at < cur.returned_at
            near = cur.source != ep.source and abs(cur.left_at - ep.left_at) <= tolerance
            if overlap or near:
                out.append(i)
            i += 1
        return sorted(out)

    def remove_departure(self, left_at: datetime, keep_sources: Collection[str] = ()) -> bool:
        """Drop the episode departing at ``left_at`` (whole seconds) unless its source
        is one of ``keep_sources``; returns whether one was removed."""
        target = int(left_at.timestamp())
        for i, cur in enumerate(self._items):
            if int(cur.left_at.timestamp()) == target and cur.source not in keep_sources:
                self._delete(i)
                return True
        return False

    def exclude(self, start: datetime, end: datetime) -> int:
        """Mark episodes departing in ``[start, end)`` as kind ``x`` (idempotent)."""
        lo, hi = to_utc_seconds(start, "start"), to_utc_seconds(end, "end")
        n = 0
        for i, cur in enumerate(self._items):
            if lo <= cur.left_at < hi and cur.kind != "x":
                self._orig[i] = cur.kind
                self._items[i] = replace(cur, kind="x")
                n += 1
        return n

    def include(self, start: datetime, end: datetime) -> int:
        """Restore the original kind of excluded episodes departing in ``[start, end)``."""
        lo, hi = to_utc_seconds(start, "start"), to_utc_seconds(end, "end")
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
        """Rebuild from columns; any malformed input raises ValueError."""
        if not isinstance(cols, dict) or "v" not in cols:
            raise ValueError("episode columns: missing version key")
        if cols["v"] != COLUMNS_VERSION:
            raise ValueError(f"episode columns: unsupported version {cols['v']!r}")
        try:
            lefts, rets = cols["l"], cols["r"]
            kinds, dts, srcs = cols["k"], cols["dt"], cols["src"]
            n = len(lefts)
            orig = cols.get("ok", _NOT_EXCLUDED * n)
            if not (len(rets) == len(kinds) == len(dts) == len(srcs) == len(orig) == n):
                raise ValueError("episode columns: length mismatch")
            if not all(isinstance(o, str) and o in _ORIG_KINDS for o in orig):
                raise ValueError("episode columns: invalid original kind")
            rows = [
                (
                    Episode(
                        datetime.fromtimestamp(lefts[i], UTC),
                        datetime.fromtimestamp(rets[i], UTC),
                        kinds[i],
                        dts[i],
                        srcs[i],
                    ),
                    orig[i],
                )
                for i in range(n)
            ]
        except (KeyError, TypeError, OverflowError, OSError) as err:
            raise ValueError(f"episode columns: malformed ({err!r})") from err
        rows.sort(key=lambda row: row[0].left_at)  # stable
        rows = rows[-MAX_EPISODES:]
        store = cls()
        store._items = [ep for ep, _ in rows]
        store._long = Counter(
            (ep.left_at, ep.returned_at) for ep in store._items if ep.duration > LONG_ROW
        )
        store._orig = [
            (o if o in "et" else "e") if ep.kind == "x" else _NOT_EXCLUDED for ep, o in rows
        ]
        return store

"""House aggregation (spec §4.8): who is the first to come home, and how sure.

Per person away the served distribution ``F_i`` (``survival.ArrivalDistribution``).
Independent persons give ``F_ind = 1 - prod(1 - F_i)``; persons who always come back
together give ``F_max = max_i F_i``. The house serves

    ``F = (1 - rho) F_ind + rho F_max``

where ``rho`` is the smoothed share of first arrivals into an empty house followed by
a second arrival within 5 min (``CoArrival``: ``(joint + 1) / (total + 3)``). Persons
whose latest fixes are within 300 m of each other while both move are in the same car
(``colocated_pairs``): they are one unit of the aggregation, with the pointwise
maximum of their distributions. ``F`` is the one house distribution: the house
probability is ``F(horizon)`` and every house time is read from it.

Coordinates exist only at runtime (``PositionFix.latitude``/``longitude``): nothing in
this module stores or returns them; ``CoArrival.to_dict`` holds two counts.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from .base import PositionFix
from .evidence import haversine_m
from .survival import GRID, ArrivalDistribution, Distribution, _monotone

CO_ARRIVAL_WINDOW_MINUTES = 5.0  # a second arrival this soon after the first: together
CO_ARRIVAL_PRIOR_JOINT = 1  # (joint + 1) / (total + 3)
CO_ARRIVAL_PRIOR_TOTAL = 3
COLOCATED_DISTANCE_M = 300.0  # two persons this close while both move: one car
MOVING_KMH = 10.0  # ground speed over the recent fixes above which a person moves
COLOCATION_MAX_AGE_MINUTES = 10.0  # positions older than this say nothing about now
COLOCATION_MAX_GAP_MINUTES = 10.0  # longest gap a position is interpolated across
SPEED_WINDOW_MINUTES = 10.0  # ground speed: newest fix against the oldest within this
MIN_SPEED_SPAN_MINUTES = 1.0
MAX_FIX_ACCURACY_M = 250.0
# Episode kinds that were real absences (a routine one, a trip); others are left out.
AWAY_KINDS = frozenset("et")


# ------------------------------------------------------------- co-arrival share
@dataclass
class CoArrival:
    """Counts of first arrivals into an empty house (``total``) and of those followed
    by a second person within ``CO_ARRIVAL_WINDOW_MINUTES`` (``joint``)."""

    joint: int = 0
    total: int = 0

    def rho(self) -> float:
        """The smoothed co-arrival share ``(joint + 1) / (total + 3)``."""
        return (self.joint + CO_ARRIVAL_PRIOR_JOINT) / (self.total + CO_ARRIVAL_PRIOR_TOTAL)

    def observe(self, first_arrival: datetime, others: Iterable[datetime | None]) -> None:
        """One first arrival into an empty house at ``first_arrival``.

        ``others``: the arrival of each other person who was away then (None: not back
        yet). Joint when one of them arrived within the window. Without anybody else
        away there was nobody to arrive together with: not an observation.
        """
        others = list(others)
        if not others:
            return
        window = timedelta(minutes=CO_ARRIVAL_WINDOW_MINUTES)
        joint = any(t is not None and abs(t - first_arrival) <= window for t in others)
        self.total += 1
        self.joint += int(joint)

    def add(self, joint: bool) -> None:
        """One observation whose outcome is already known."""
        self.total += 1
        self.joint += int(joint)

    def to_dict(self) -> dict[str, int]:
        return {"j": self.joint, "n": self.total}

    @classmethod
    def from_dict(cls, data: Any) -> CoArrival:
        """Validated counts; anything unreadable gives the prior (no observation)."""
        if not isinstance(data, dict):
            return cls()
        j, n = data.get("j"), data.get("n")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (j, n)):
            return cls()
        if not 0 <= j <= n or n > 10**9:
            return cls()
        return cls(joint=j, total=n)


def same_departure(left: datetime | None, other: datetime | None) -> bool:
    """Two persons who left within ``CO_ARRIVAL_WINDOW_MINUTES`` of each other are
    taken to be in the same car: their arrivals do not teach the co-arrival share
    (the GPS co-location misses most shared trips of a phone reporting every few
    minutes; fix round 1 of Task 15)."""
    if left is None or other is None:
        return False
    return abs((left - other).total_seconds()) <= CO_ARRIVAL_WINDOW_MINUTES * 60.0


def co_arrival_from_episodes(
    episodes: Mapping[str, Iterable[tuple[float, float, str]]], until: datetime
) -> CoArrival:
    """The co-arrival counts the stored absences imply (warm-up after an upgrade).

    ``episodes``: per person ``(left epoch, returned epoch, kind)``. A first arrival is
    a return while every person was away; only first arrivals before ``until`` count,
    and not those of a pair that left together (``same_departure``). The stored
    absences keep no positions: the GPS co-location of the live rule is not applied
    (a prior that the live counting refines).
    O(E log E) over all the persons' episodes: run on a snapshot, outside the locks.
    """
    events: list[tuple[float, int, str, float]] = []
    for pid, rows in episodes.items():
        for left, back, kind in rows:
            if kind in AWAY_KINDS and back > left:
                events.append((left, 1, pid, back))
                events.append((back, 0, pid, back))
    co = CoArrival()
    persons = set(episodes)
    if len(persons) < 2:
        return co
    events.sort()
    away: dict[str, int] = {}
    back_of: dict[str, float] = {}
    left_of: dict[str, float] = {}
    limit = until.timestamp()
    window = CO_ARRIVAL_WINDOW_MINUTES * 60.0
    for ts, leaving, pid, back in events:
        if leaving:
            away[pid] = away.get(pid, 0) + 1
            back_of[pid], left_of[pid] = back, ts
            continue
        if len(away) == len(persons) and ts < limit:
            others = [q for q in persons if q != pid]
            if not any(abs(left_of[q] - left_of[pid]) <= window for q in others):
                co.add(any(abs(back_of[q] - ts) <= window for q in others))
        away[pid] -= 1
        if not away[pid]:
            del away[pid]
    return co


def episodes_of_columns(cols: Any) -> list[tuple[float, float, str]]:
    """``(left, returned, kind)`` rows of a stored ``episodes`` block (unreadable: [])."""
    if not isinstance(cols, dict):
        return []
    lefts, rets, kinds = cols.get("l"), cols.get("r"), cols.get("k")
    if not (isinstance(lefts, list) and isinstance(rets, list) and isinstance(kinds, str)):
        return []
    if not len(lefts) == len(rets) == len(kinds):
        return []
    rows = []
    for left, back, kind in zip(lefts, rets, kinds, strict=True):
        if isinstance(left, int | float) and isinstance(back, int | float):
            rows.append((float(left), float(back), kind))
    return rows


# ---------------------------------------------------------------- co-location
def _usable(fixes: Iterable[PositionFix], max_accuracy_m: float) -> list[PositionFix]:
    out = [
        f
        for f in fixes
        if f.latitude is not None
        and f.longitude is not None
        and math.isfinite(f.latitude)
        and math.isfinite(f.longitude)
        and (f.accuracy_m is None or f.accuracy_m <= max_accuracy_m)
    ]
    out.sort(key=lambda f: f.ts)
    return out


def _position_at(track: Sequence[PositionFix], at: datetime) -> tuple[float, float] | None:
    """Position at ``at``: a fix of that time, or interpolated between two close ones."""
    times = [f.ts for f in track]
    i = bisect.bisect_left(times, at)
    if i < len(track) and track[i].ts == at:
        return track[i].latitude, track[i].longitude  # type: ignore[return-value]
    if i == 0 or i == len(track):
        return None
    a, b = track[i - 1], track[i]
    span = (b.ts - a.ts).total_seconds()
    if span <= 0 or span > COLOCATION_MAX_GAP_MINUTES * 60.0:
        return None
    x = (at - a.ts).total_seconds() / span
    return (
        a.latitude + x * (b.latitude - a.latitude),  # type: ignore[operator]
        a.longitude + x * (b.longitude - a.longitude),  # type: ignore[operator]
    )


def _moving(track: Sequence[PositionFix]) -> bool:
    """Ground speed between the newest fix and the oldest within the speed window."""
    last = track[-1]
    first = next(
        (f for f in track if (last.ts - f.ts).total_seconds() <= SPEED_WINDOW_MINUTES * 60.0),
        last,
    )
    seconds = (last.ts - first.ts).total_seconds()
    if seconds < MIN_SPEED_SPAN_MINUTES * 60.0:
        return False
    metres = haversine_m(first.latitude, first.longitude, last.latitude, last.longitude)  # type: ignore[arg-type]
    return metres / seconds * 3.6 >= MOVING_KMH


def colocated_pairs(
    tracks: Mapping[str, Iterable[PositionFix]],
    now: datetime,
    *,
    max_accuracy_m: float = MAX_FIX_ACCURACY_M,
) -> set[frozenset[str]]:
    """Pairs of persons in the same vehicle now (spec §4.8).

    Both move (ground speed ``>= MOVING_KMH``), and at the time of the older of their
    two latest fixes (``<= COLOCATION_MAX_AGE_MINUTES`` before ``now``) they were
    within ``COLOCATED_DISTANCE_M``: the other person's position at that time is
    interpolated between its fixes, since two phones rarely report together.
    Fixes without coordinates or less accurate than ``max_accuracy_m`` are ignored.
    """
    usable = {pid: _usable(fixes, max_accuracy_m) for pid, fixes in tracks.items()}
    moving = {
        pid: track
        for pid, track in usable.items()
        if track
        and (now - track[-1].ts).total_seconds() <= COLOCATION_MAX_AGE_MINUTES * 60.0
        and _moving(track)
    }
    names = sorted(moving)
    pairs: set[frozenset[str]] = set()
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            at = min(moving[a][-1].ts, moving[b][-1].ts)
            if (now - at).total_seconds() > COLOCATION_MAX_AGE_MINUTES * 60.0:
                continue
            pa, pb = _position_at(moving[a], at), _position_at(moving[b], at)
            if pa is None or pb is None:
                continue
            if haversine_m(pa[0], pa[1], pb[0], pb[1]) <= COLOCATED_DISTANCE_M:
                pairs.add(frozenset((a, b)))
    return pairs


# ------------------------------------------------------- the house distribution
def _groups(names: Sequence[str], colocated: Iterable[frozenset[str]]) -> list[list[str]]:
    """Persons joined by co-located pairs (transitively); pairs with others ignored."""
    parent = {n: n for n in names}

    def root(n: str) -> str:
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for pair in colocated:
        members = [n for n in pair if n in parent]
        for other in members[1:]:
            parent[root(other)] = root(members[0])
    groups: dict[str, list[str]] = {}
    for n in names:
        groups.setdefault(root(n), []).append(n)
    return list(groups.values())


def house_distribution(
    dists: Mapping[str, Distribution],
    rho: float,
    colocated: Iterable[frozenset[str]] = (),
) -> ArrivalDistribution:
    """The house's first-arrival distribution ``(1 - rho) F_ind + rho F_max``.

    ``dists``: the served distribution of each person away (minutes from the same
    now). ``colocated``: pairs in the same vehicle; each group of them counts as one
    person with the pointwise maximum of its members. ``rho`` is clamped to [0, 1]
    (NaN: 0). The GPS fields (``source``) are taken over like ``first_arrival``.
    """
    if not dists:
        raise ValueError("house_distribution needs at least one person away")
    rho = min(max(rho, 0.0), 1.0) if not math.isnan(rho) else 0.0
    names = sorted(dists)
    units = [
        [max(dists[n].values[i] for n in group) for i in range(len(GRID))]
        for group in _groups(names, colocated)
    ]
    if len(units) == 1:  # one unit: F_ind == F_max == its own distribution
        values = units[0]
    else:
        values = [
            (1.0 - rho) * (1.0 - math.prod(1.0 - u[i] for u in units))
            + rho * max(u[i] for u in units)
            for i in range(len(GRID))
        ]
    items = list(dists.values())
    return ArrivalDistribution(
        _monotone(values),
        kinematic_mass=max(getattr(d, "kinematic_mass", 0.0) for d in items),
        min_minutes=min(getattr(d, "min_minutes", 0.0) for d in items),
        bound_mass=max(getattr(d, "bound_mass", 0.0) for d in items),
    )

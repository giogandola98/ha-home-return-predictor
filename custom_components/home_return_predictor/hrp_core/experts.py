"""Experts of the habit model (spec §4.4). Standard library only.

Each expert turns the history into weighted *residual durations* (minutes still
to go) for the current situation: left at ``t0``, away ``d`` minutes, local clock
time ``c``, day type ``y``.

- **Departure view**: past absences longer than ``d``; weight = circular Gaussian
  kernel on the departure time of day (σ = 75 min) × day weight; residual
  ``duration − d``.
- **Clock view**: past absences still running when the clock showed ``c``, at offset
  ``o = (c − departure tod) mod 24 h`` and ``o + 24 h``; weight = log-ratio kernel
  ``exp(−½ (ln((d+30)/(o+30)) / 0.8)²)`` × day weight; residual ``duration − o``.
- **Duration only**: past absences longer than ``d``, weight 1.

Departure and clock views come in four variants: day weight aware (see
:func:`daytype.day_weight`) or blind, and memory long (no decay) or short
(half-life of 30 observed days on the evidence clock). Nine experts in total.

Trips (kind ``t``) stay in every risk set as long durations; excluded episodes
(kind ``x``) are ignored, as are episodes that had not returned by ``now``.
Times of day are local wall-clock minutes in the model timezone; durations are
elapsed real minutes (on a DST day the clock-view offset is off by the shift).
Pairs come in history order (by departure; per episode, offset ``o`` first).
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, tzinfo
from typing import Literal

from .clock import EvidenceClock
from .daytype import day_weight
from .types import DAY_TYPES, DayType, Episode

View = Literal["departure", "clock", "duration"]

DAY_MINUTES = 1440.0
DEPARTURE_SIGMA_MINUTES = 75.0
LOG_RATIO_SCALE = 0.8
LOG_RATIO_OFFSET_MINUTES = 30.0
SHORT_MEMORY_HALF_LIFE_DAYS = 30.0


@dataclass(frozen=True, slots=True)
class Situation:
    """The absence being predicted: departure, the current time, the day type.

    Both datetimes are normalised to UTC, so elapsed time is real time even when
    the inputs share a local tzinfo across a DST change.
    """

    left_at: datetime
    now: datetime
    day_type: DayType

    def __post_init__(self) -> None:
        for name in ("left_at", "now"):
            value = getattr(self, name)
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")
            object.__setattr__(self, name, value.astimezone(UTC))
        if self.now < self.left_at:
            raise ValueError("now is before left_at")
        if self.day_type not in DAY_TYPES:
            raise ValueError(f"invalid day_type {self.day_type!r}")

    @property
    def elapsed_minutes(self) -> float:
        return (self.now - self.left_at).total_seconds() / 60.0


@dataclass(frozen=True, slots=True)
class Expert:
    name: str
    view: View
    day_aware: bool
    short_memory: bool


def _make_experts() -> tuple[Expert, ...]:
    out: list[Expert] = []
    views: tuple[View, ...] = ("departure", "clock")
    for view in views:
        for aware in (True, False):
            for short in (False, True):
                name = f"{view}_{'aware' if aware else 'blind'}_{'short' if short else 'long'}"
                out.append(Expert(name, view, aware, short))
    out.append(Expert("duration", "duration", False, False))
    return tuple(out)


EXPERTS: tuple[Expert, ...] = _make_experts()


def _tod_minutes(value: datetime) -> float:
    """Local wall-clock minutes since midnight (``value`` already local)."""
    return value.hour * 60.0 + value.minute + value.second / 60.0


class PreparedHistory:
    """Per-episode arrays of the usable history, plus per-absence weight caches.

    Built once per history change by :func:`prepare`; the departure-view and
    memory weights depend only on the absence (departure, day type) and are
    cached for it, the clock-view kernel for the last ``now``.
    """

    __slots__ = (
        "_abs_cache",
        "_abs_key",
        "_clock_cache",
        "_clock_key",
        "days",
        "dtype",
        "dur",
        "half_life",
        "rank",
        "ret",
        "tod",
        "tz",
        "weekday",
    )

    def __init__(
        self,
        episodes: Sequence[Episode],
        days: Sequence[date],
        tz: tzinfo,
        short_memory_half_life_days: float = SHORT_MEMORY_HALF_LIFE_DAYS,
    ) -> None:
        self.tz = tz
        self.half_life = max(float(short_memory_half_life_days), 1e-6)
        self.days: tuple[date, ...] = tuple(sorted(days))
        self.ret: list[float] = []
        self.dur: list[float] = []
        self.tod: list[float] = []
        self.weekday: list[int] = []
        self.dtype: list[DayType] = []
        self.rank: list[int] = []  # observed days up to and including the episode's day
        for ep in episodes:
            local = ep.left_at.astimezone(tz)
            self.ret.append(ep.returned_at.timestamp())
            self.dur.append(ep.duration.total_seconds() / 60.0)
            self.tod.append(_tod_minutes(local))
            self.weekday.append(local.weekday())
            self.dtype.append(ep.day_type)
            self.rank.append(bisect_right(self.days, local.date()))
        self._abs_key: tuple[datetime, str] | None = None
        self._abs_cache: tuple[list[float], list[float], list[float]] = ([], [], [])
        self._clock_key: tuple[datetime, datetime] | None = None
        self._clock_cache: list[tuple[int, float, float]] = []

    def __len__(self) -> int:
        return len(self.dur)

    def absence_weights(self, s: Situation) -> tuple[list[float], list[float], list[float]]:
        """(departure kernel, day weight, short-memory weight) per episode."""
        key = (s.left_at, s.day_type)
        if self._abs_key != key:
            local = s.left_at.astimezone(self.tz)
            tod, wd = _tod_minutes(local), local.weekday()
            today = local.date()
            # The current absence makes today an observed day (if it is not one yet).
            now_rank = bisect_right(self.days, today)
            if not (now_rank and self.days[now_rank - 1] == today):
                now_rank += 1
            dep: list[float] = []
            for t in self.tod:
                delta = abs(t - tod) % DAY_MINUTES
                delta = min(delta, DAY_MINUTES - delta) / DEPARTURE_SIGMA_MINUTES
                dep.append(math.exp(-0.5 * delta * delta))
            day = [
                day_weight(w, k, wd, s.day_type)
                for w, k in zip(self.weekday, self.dtype, strict=True)
            ]
            mem = [0.5 ** ((now_rank - r) / self.half_life) for r in self.rank]
            self._abs_key, self._abs_cache = key, (dep, day, mem)
        return self._abs_cache

    def clock_kernel(self, s: Situation) -> list[tuple[int, float, float]]:
        """(episode index, residual, log-ratio kernel) of the clock view at ``s``."""
        key = (s.left_at, s.now)  # the kernel does not depend on the day type
        if self._clock_key != key:
            d = s.elapsed_minutes
            c = _tod_minutes(s.now.astimezone(self.tz))
            now_ts = s.now.timestamp()
            num = math.log(d + LOG_RATIO_OFFSET_MINUTES)
            out: list[tuple[int, float, float]] = []
            log, exp, inv = math.log, math.exp, 1.0 / LOG_RATIO_SCALE
            for i, (t, dur, ret) in enumerate(zip(self.tod, self.dur, self.ret, strict=True)):
                if ret > now_ts:
                    continue
                off = (c - t) % DAY_MINUTES
                while dur > off:  # offsets o and o + 24 h (the next one is longer)
                    z = (num - log(off + LOG_RATIO_OFFSET_MINUTES)) * inv
                    out.append((i, dur - off, exp(-0.5 * z * z)))
                    if off >= DAY_MINUTES:
                        break
                    off += DAY_MINUTES
            self._clock_key, self._clock_cache = key, out
        return self._clock_cache


def prepare(
    episodes: Sequence[Episode],
    clock: EvidenceClock | None,
    tz: tzinfo,
    short_memory_half_life_days: float = SHORT_MEMORY_HALF_LIFE_DAYS,
) -> PreparedHistory:
    """Arrays of the usable history (kinds ``e`` and ``t``, sorted by departure).

    ``clock`` gives the observed days for the short-memory experts; without one it
    is built from these episodes (routine departures only, trips do not age).
    ``short_memory_half_life_days`` is the half-life of the short-memory weights, in
    observed days (the advanced option, default 30).
    """
    usable = sorted((e for e in episodes if e.kind != "x"), key=lambda e: e.left_at)
    if clock is None:
        clock = EvidenceClock(usable, tz, trips=[e for e in usable if e.kind == "t"])
    return PreparedHistory(usable, clock.days, tz, short_memory_half_life_days)


def residuals(expert: Expert, history: PreparedHistory, s: Situation) -> list[tuple[float, float]]:
    """Weighted residual durations ``(minutes, weight)`` of ``expert`` at ``s``.

    Every residual and every weight is strictly positive.
    """
    out: list[tuple[float, float]] = []
    if expert.view == "clock":
        _, day, mem = history.absence_weights(s)
        for i, res, k in history.clock_kernel(s):
            w = k
            if expert.day_aware:
                w *= day[i]
            if expert.short_memory:
                w *= mem[i]
            if w > 0.0:
                out.append((res, w))
        return out
    d = s.elapsed_minutes
    now_ts = s.now.timestamp()
    if expert.view == "duration":
        for dur, ret in zip(history.dur, history.ret, strict=True):
            if dur > d and ret <= now_ts:
                out.append((dur - d, 1.0))
        return out
    dep, day, mem = history.absence_weights(s)
    for i, dur in enumerate(history.dur):
        if dur <= d or history.ret[i] > now_ts:
            continue
        w = dep[i]
        if expert.day_aware:
            w *= day[i]
        if expert.short_memory:
            w *= mem[i]
        if w > 0.0:
            out.append((dur - d, w))
    return out

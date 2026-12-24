"""Distribution of the time until a person (or the first of several) arrives home.

The return probability answers "home within the horizon?"; a heating decision needs
the whole distribution of the arrival time: preheating ``L`` minutes ahead is right
when ``P(arrival <= now + L) >= c``, i.e. when ``now >= q_c(arrival) - L``. Since 0.6.0
the published probability *is* ``F(horizon)`` of the served distribution.

Per person (pure Python, no numpy):

* ``Distribution`` is the CDF on ``GRID`` (5-min steps for a day, 30-min steps up to
  14 days). ``from_residuals`` smooths an expert's weighted residual durations
  (``max(10 min, 10 %)`` wide) and mixes in ``long_tail`` with a pseudo-weight, so a
  thin or empty risk set falls back to the tail. ``habit.Habit`` mixes the experts.
* ``long_tail``: a daily return hazard (the share of past absences longer than the
  current one that ended within the next day, shrunk to a default going from "same
  day" to "a trip of days", ``target_day_hazard``), spread over the day by the
  habitual arrival times of day. With no history it is the cold-start model.
* ``apply_evidence`` (spec §4.6): the GPS evidence moves the mass inside the horizon
  to ``pi = sigma(logit F_habit(H) + ln LR)``; with a kinematic ETA that mass sits on
  a normal around it, otherwise the habit shape inside the horizon is kept. Then the
  physical bound ``distance / MAX_TRAVEL_SPEED_KMH`` truncates the distribution.

The house: the first arrival among the persons away, assumed independent
``F = 1 - prod(1 - F_i)`` (Phase 4 adds the co-arrival share).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import accumulate, repeat
from operator import add, mul
from typing import Any

from .experts import PreparedHistory, Situation

DAY_MINUTES = 1440.0
PSEUDO_WEIGHT = 1.5  # weight of the long-absence tail against an expert's residuals
LONG_ABSENCE_MINUTES = 12 * 60.0

# Grid of minutes from now: 5-min steps for a day, 30-min steps up to 14 days.
GRID: tuple[float, ...] = tuple(
    [5.0 * i for i in range(int(DAY_MINUTES / 5) + 1)]
    + [DAY_MINUTES + 30.0 * i for i in range(1, int(13 * DAY_MINUTES / 30) + 1)]
)
MAX_MINUTES = GRID[-1]
# P(back within the next day) when the history has no absence as long as the current
# one: SHORT_DAY_HAZARD up to LONG_ABSENCE_MINUTES (an outing ends the same day), down
# to LONG_DAY_HAZARD at TRIP_MINUTES (then it is a trip of days), linear in between.
SHORT_DAY_HAZARD = 0.9
LONG_DAY_HAZARD = 0.2
TRIP_MINUTES = 24 * 60.0  # away a whole day without such a habit: a trip
ARRIVAL_TOD_SIGMA_MINUTES = 75.0
ARRIVAL_TOD_FLOOR = 0.1  # share of the time-of-day density spread uniformly
SMOOTHING_MIN_MINUTES = 10.0
SMOOTHING_FRACTION = 0.1  # residual duration spread: max(10 min, 10 %)
KINEMATIC_SPREAD_FRACTION = 0.25
KINEMATIC_SPREAD_MIN_MINUTES = 5.0
QUANTILES: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)
CDF_POINTS: tuple[int, ...] = (15, 30, 60, 90, 120, 180, 240, 360, 480, 720, 1440)

_SLOT = 5.0  # minutes per time-of-day slot (and per tail integration step)
_SLOTS = int(DAY_MINUTES / _SLOT)


def minute_of_day(dt: datetime) -> float:
    """Minutes since local midnight (``dt`` already local)."""
    return dt.hour * 60.0 + dt.minute + dt.second / 60.0


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True)
class Distribution:
    """CDF of the minutes until the arrival, on ``GRID`` (``F(0) = 0``)."""

    values: tuple[float, ...]

    def cdf(self, minutes: float) -> float:
        """P(arrival <= now + minutes)."""
        if minutes <= 0:
            return 0.0
        if minutes >= MAX_MINUTES:
            return self.values[-1]
        i = bisect.bisect_right(GRID, minutes)
        x0, x1 = GRID[i - 1], GRID[i]
        y0, y1 = self.values[i - 1], self.values[i]
        return y0 + (y1 - y0) * (minutes - x0) / (x1 - x0)

    def quantile(self, q: float) -> float | None:
        """Minutes until the arrival with probability ``q``; None beyond the grid."""
        if q <= 0:
            return 0.0
        i = bisect.bisect_left(self.values, q)
        if i >= len(self.values):
            return None
        if i == 0:
            return GRID[0]
        x0, x1 = GRID[i - 1], GRID[i]
        y0, y1 = self.values[i - 1], self.values[i]
        return x1 if y1 <= y0 else x0 + (x1 - x0) * (q - y0) / (y1 - y0)

    def quantiles(self, qs: Iterable[float] = QUANTILES) -> dict[float, float | None]:
        return {q: self.quantile(q) for q in qs}

    def truncate(self, minutes: float) -> Distribution:
        """Condition on the arrival being later than ``minutes`` (``cdf(minutes) == 0``).

        Always a plain ``Distribution``: the evidence fields of an ``ArrivalDistribution``
        describe *that* CDF and would be stale after a cut.
        """
        return Distribution(_monotone(_truncate(list(self.values), minutes)))

    def mix(self, others: Sequence[Distribution], weights: Sequence[float]) -> Distribution:
        """Weighted mean of ``self`` and ``others``; ``weights[0]`` belongs to ``self``.

        The weights are normalised (they must be non-negative with a positive sum).
        """
        dists = [self, *others]
        if len(weights) != len(dists):
            raise ValueError("one weight per distribution (self first)")
        if any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError("weights must be non-negative with a positive sum")
        total = sum(weights)
        values = [
            sum(w * d.values[i] for w, d in zip(weights, dists, strict=True)) / total
            for i in range(len(GRID))
        ]
        return Distribution(_monotone(values))


@dataclass(frozen=True)
class ArrivalDistribution(Distribution):
    """The served distribution: a ``Distribution`` that remembers what the GPS did."""

    kinematic_mass: float = 0.0  # share put on the GPS ETA
    min_minutes: float = 0.0  # physical lower bound applied (0 = none)
    bound_mass: float = 0.0  # habit mass before ``min_minutes`` (removed by the bound)

    @property
    def source(self) -> str:
        """``gps`` when the position changed the distribution (a kinematic share, or a
        travel bound that removed habit mass), else ``habit``: the one GPS-source rule
        of the person's ``eta_source`` and the house ``source``."""
        return "gps" if self.kinematic_mass > 0.01 or self.bound_mass > 0.01 else "habit"


def _monotone(values: Sequence[float]) -> tuple[float, ...]:
    out, top = [], 0.0
    for v in values:
        top = min(max(top, v), 1.0)
        out.append(top)
    out[0] = 0.0
    return tuple(out)


# ------------------------------------------------------------- residual smoothing
def _residual_cdf(pairs: Sequence[tuple[float, float]]) -> list[float]:
    """Weighted, smoothed CDF of residual durations (``(minutes, weight)``, minutes > 0)."""
    total = sum(w for _, w in pairs)
    acc = [0.0] * len(GRID)
    if total <= 0:
        return acc
    tail = [0.0] * (len(GRID) + 1)  # weight whose CDF is already 1 from index i on
    for r, w in pairs:
        s = max(SMOOTHING_MIN_MINUTES, SMOOTHING_FRACTION * r)
        base = _phi(-r / s)  # truncate at 0 (the arrival is in the future)
        norm = 1.0 - base
        lo = bisect.bisect_left(GRID, max(r - 5 * s, 0.0))
        hi = bisect.bisect_right(GRID, r + 5 * s)
        for i in range(lo, min(hi, len(GRID))):
            acc[i] += w * (_phi((GRID[i] - r) / s) - base) / norm
        tail[min(hi, len(GRID))] += w
    running = 0.0
    for i in range(len(GRID)):
        running += tail[i]
        acc[i] = (acc[i] + running) / total
    return acc


def _smoothed_at(r: float, indices: Sequence[int]) -> list[float]:
    """The smoothed CDF of one residual ``r`` at ``GRID[j]`` for each ``j`` of
    ``indices`` (the terms of ``_residual_cdf_at``, without their weight)."""
    s = max(SMOOTHING_MIN_MINUTES, SMOOTHING_FRACTION * r)
    lo = bisect.bisect_left(GRID, max(r - 5 * s, 0.0))
    hi = bisect.bisect_right(GRID, r + 5 * s)
    out = []
    base = None
    for j in indices:
        if j >= hi:
            out.append(1.0)
        elif j < lo:
            out.append(0.0)
        else:
            if base is None:
                base = _phi(-r / s)
            out.append((_phi((GRID[j] - r) / s) - base) / (1.0 - base))
    return out


def _residual_cdf_at(pairs: Sequence[tuple[float, float]], index: int) -> float:
    """``_residual_cdf(pairs)[index]`` without the rest of the grid (same terms)."""
    total = sum(w for _, w in pairs)
    if total <= 0:
        return 0.0
    i = index
    acc = 0.0
    for r, w in pairs:
        s = max(SMOOTHING_MIN_MINUTES, SMOOTHING_FRACTION * r)
        lo = bisect.bisect_left(GRID, max(r - 5 * s, 0.0))
        hi = bisect.bisect_right(GRID, r + 5 * s)
        if i >= hi:
            acc += w
        elif i >= lo:
            base = _phi(-r / s)
            acc += w * (_phi((GRID[i] - r) / s) - base) / (1.0 - base)
    return min(max(acc / total, 0.0), 1.0)


# Residual binning of the served habit distribution: a residual is split between the
# two nearest centres of a grid whose spacing is 1/RESIDUAL_BINS of the smoothing width
# (linear split, the mean is kept). Off by < 5e-4 from smoothing every residual alone,
# and at most a few hundred smoothings whatever the history length.
RESIDUAL_BINS = 10
_LINEAR_MAX = SMOOTHING_MIN_MINUTES / SMOOTHING_FRACTION  # 100 min: width 10 below
_LINEAR_STEP = SMOOTHING_MIN_MINUTES / RESIDUAL_BINS
_LOG_STEP = math.log1p(SMOOTHING_FRACTION / RESIDUAL_BINS)
_LINEAR_BINS = round(_LINEAR_MAX / _LINEAR_STEP)


def _bin_centre(m: int) -> float:
    if m <= _LINEAR_BINS:
        return m * _LINEAR_STEP
    return _LINEAR_MAX * math.exp((m - _LINEAR_BINS) * _LOG_STEP)


def _bin_coordinate(r: float) -> float:
    if r <= _LINEAR_MAX:
        return r / _LINEAR_STEP
    return _LINEAR_BINS + math.log(r / _LINEAR_MAX) / _LOG_STEP


def bin_weighted(rs: Sequence[float], ws: Sequence[float]) -> list[tuple[float, float]]:
    """Residuals ``rs`` (minutes > 0) with weights ``ws`` moved onto the residual bins,
    as ``(centre, weight)`` by centre ascending."""
    if not rs:
        return []
    top = max(rs)
    acc = [0.0] * (int(_bin_coordinate(top)) + 2)
    lin = 1.0 / _LINEAR_STEP
    inv = 1.0 / _LOG_STEP
    edge, first, shift, log = _LINEAR_MAX, _LINEAR_BINS, math.log(_LINEAR_MAX), math.log
    for r, w in zip(rs, ws, strict=True):
        u = r * lin if r <= edge else first + (log(r) - shift) * inv
        m = int(u)
        f = (u - m) * w
        acc[m] += w - f
        acc[m + 1] += f
    return [(_bin_centre(m), a) for m, a in enumerate(acc) if a > 0.0]


def from_residuals(
    pairs: Sequence[tuple[float, float]], tail: Distribution, pseudo: float = PSEUDO_WEIGHT
) -> Distribution:
    """Smooth ``(minutes, weight)`` residuals into a CDF and mix in ``tail``.

    The tail carries ``pseudo`` weight against the residuals' total weight, so a thin
    or empty set falls back to it smoothly (no residuals: exactly the tail).
    """
    pairs = [(r, w) for r, w in pairs if r > 0 and w > 0]
    weight = sum(w for _, w in pairs)
    if weight <= 0:
        return Distribution(tail.values)
    habit = Distribution(_monotone(_residual_cdf(pairs)))
    return habit.mix([tail], [weight, pseudo])


# -------------------------------------------------------------------- long tail
_TOD_STEP = 0.5  # arrival times of day are binned to 30 s (linear split)
_TOD_SUB = int(_SLOT / _TOD_STEP)  # sub-positions per slot
_TOD_REACH = int(4 * ARRIVAL_TOD_SIGMA_MINUTES / _SLOT)  # slots each side (4 sigma)


def _tod_kernels() -> list[list[float]]:
    """Kernel over the slots ``-reach..reach`` for each sub-position of the arrival."""
    sigma = ARRIVAL_TOD_SIGMA_MINUTES
    norm = 1.0 / (sigma * math.sqrt(2 * math.pi))
    out = []
    for sub in range(_TOD_SUB):
        offset = sub * _TOD_STEP
        row = []
        for j in range(-_TOD_REACH, _TOD_REACH + 1):
            diff = abs(j * _SLOT - offset)
            row.append(norm * math.exp(-0.5 * (diff / sigma) ** 2) if diff < 4 * sigma else 0.0)
        out.append(row)
    return out


_TOD_KERNELS = _tod_kernels()


def _tod_density(pts: Sequence[tuple[float, float]]) -> list[float]:
    """Density per minute of the arrival time of day from ``(tod, weight)`` points.

    One value per 5-min slot (its start). The arrival times are binned to 30 s first,
    so the cost does not grow with the history beyond 2880 bins.
    """
    total = sum(w for _, w in pts)
    if total <= 0:
        return [1.0 / DAY_MINUTES] * _SLOTS
    cells = int(DAY_MINUTES / _TOD_STEP)
    bins = [0.0] * cells
    for a, w in pts:
        u = (a % DAY_MINUTES) / _TOD_STEP
        m = int(u)
        f = u - m
        bins[m % cells] += w * (1.0 - f)
        bins[(m + 1) % cells] += w * f
    width = 2 * _TOD_REACH + 1
    acc = [0.0] * (_SLOTS + width)  # slot j of the day at index j + reach (unwrapped)
    for m, w in enumerate(bins):
        if w == 0.0:
            continue
        slot, sub = divmod(m, _TOD_SUB)
        # kernel centred on the arrival: slot of index (slot + k) gets row[k + reach]
        acc[slot : slot + width] = map(
            add, acc[slot : slot + width], map(mul, _TOD_KERNELS[sub], repeat(w))
        )
    dens = acc[_TOD_REACH : _TOD_REACH + _SLOTS]
    for k in range(_TOD_REACH):  # wrap the spill over midnight
        dens[_SLOTS - _TOD_REACH + k] += acc[k]
        dens[k] += acc[_TOD_REACH + _SLOTS + k]
    return [(1 - ARRIVAL_TOD_FLOOR) * k / total + ARRIVAL_TOD_FLOOR / DAY_MINUTES for k in dens]


def target_day_hazard(minutes_away: float) -> float:
    if minutes_away <= LONG_ABSENCE_MINUTES:
        return SHORT_DAY_HAZARD
    if minutes_away >= TRIP_MINUTES:
        return LONG_DAY_HAZARD
    x = (minutes_away - LONG_ABSENCE_MINUTES) / (TRIP_MINUTES - LONG_ABSENCE_MINUTES)
    return SHORT_DAY_HAZARD + x * (LONG_DAY_HAZARD - SHORT_DAY_HAZARD)


def _day_hazard(pairs: Sequence[tuple[float, float]], minutes_away: float) -> float:
    """``(duration, weight)`` of past absences -> P(back within the next day)."""
    hits = total = 0.0
    for duration, r in pairs:
        if duration <= minutes_away:
            continue
        total += r
        if duration <= minutes_away + DAY_MINUTES:
            hits += r
    target = target_day_hazard(minutes_away)
    p = (hits + PSEUDO_WEIGHT * target) / (total + PSEUDO_WEIGHT)
    return min(max(p, 0.01), 0.99)


def _hazard_cdf(
    start: float, density: Sequence[float], p_day: float, upto: int | None = None
) -> list[float]:
    """CDF with cumulative hazard ``-ln(1 - p_day)`` per day, shaped by ``density``.

    The hazard is integrated in 5-min steps (midpoint of each step) from ``start``,
    the local minute of day of now. ``upto``: only the grid points up to that index.
    """
    rate = -math.log(1.0 - p_day) * _SLOT
    first = int(((start + _SLOT / 2) % DAY_MINUTES) // _SLOT) % _SLOTS
    turned = [*density[first:], *density[:first]]
    prefix = [0.0, *accumulate(turned)]
    cycle = prefix[-1]
    last = len(GRID) if upto is None else min(upto + 1, len(GRID))
    out = []
    for i in range(last):
        steps = round(GRID[i] / _SLOT)
        days, rest = divmod(steps, _SLOTS)
        out.append(1.0 - math.exp(-rate * (days * cycle + prefix[rest])))
    return out


def long_tail(history: PreparedHistory, s: Situation) -> Distribution:
    """Long-absence tail: a daily return hazard shaped by the habitual arrival times.

    Uses the past absences that had returned by ``s.now``, weighted by the short-memory
    decay of the observed days; with an empty history it is the default hazard on a
    uniform time of day (the cold-start model).
    """
    return Distribution(_monotone(tail_values(history, s)))


def tail_values(
    history: PreparedHistory,
    s: Situation,
    upto: int | None = None,
    density_cache: dict[tuple[Any, ...], list[float]] | None = None,
) -> list[float]:
    """The raw :func:`long_tail` values on the grid (up to index ``upto``).

    ``density_cache`` keeps the arrival time-of-day density of one absence (it depends
    on the absence's departure day and on which past absences had returned by now).
    """
    d = max(s.elapsed_minutes, 0.0)
    now_ts = s.now.timestamp()
    _, _, mem = history.absence_weights(s)
    keep = [i for i in range(len(history)) if history.ret[i] <= now_ts]
    key = (s.left_at, len(keep))
    density = density_cache.get(key) if density_cache is not None else None
    if density is None:
        density = _tod_density(
            [((history.tod[i] + history.dur[i]) % DAY_MINUTES, mem[i]) for i in keep]
        )
        if density_cache is not None:
            density_cache.clear()  # one absence at a time
            density_cache[key] = density
    p_day = _day_hazard([(history.dur[i], mem[i]) for i in keep], d)
    start = minute_of_day(s.now.astimezone(history.tz))
    return _hazard_cdf(start, density, p_day, upto)


# ----------------------------------------------------------------- GPS evidence
def _truncate(values: list[float], m0: float) -> list[float]:
    """Condition a CDF on the arrival being later than ``m0`` minutes."""
    if m0 <= 0:
        return values
    f0 = Distribution(_monotone(values)).cdf(m0)
    if f0 >= 1.0 - 1e-9:
        return [0.0 if x <= m0 else 1.0 for x in GRID]
    return [0.0 if x <= m0 else (v - f0) / (1.0 - f0) for x, v in zip(GRID, values, strict=True)]


def _kinematic(eta: float, m0: float) -> list[float]:
    """Normal CDF around the GPS ETA (spread ``max(5 min, 25 %)``), from ``m0`` on."""
    eta = max(eta, m0, 1.0)
    s = max(KINEMATIC_SPREAD_MIN_MINUTES, KINEMATIC_SPREAD_FRACTION * eta)
    base = _phi((m0 - eta) / s)
    return [0.0 if x <= m0 else (_phi((x - eta) / s) - base) / (1 - base) for x in GRID]


def apply_evidence(
    habit: Distribution,
    *,
    horizon_minutes: float,
    pi: float | None = None,
    eta_minutes: float | None = None,
    min_minutes: float | None = None,
) -> ArrivalDistribution:
    """The served distribution: GPS evidence and the physical bound on the habits.

    ``pi`` (the GPS-fused probability of a return within the horizon) sets the mass
    inside the horizon: with a kinematic ETA it sits on a normal around ``eta_minutes``
    and the habits keep the rest beyond the horizon; without one the habit CDF is
    rescaled inside the horizon to ``pi`` (and beyond it to ``1 - pi``). ``pi`` None:
    no evidence, the habits are kept. Then the distribution is conditioned on an
    arrival after ``min_minutes`` (straight-line distance at the top speed).
    """
    h = horizon_minutes
    m0 = max(min_minutes or 0.0, 0.0)
    values = list(habit.values)
    kinematic = 0.0
    if pi is not None:
        pi = min(max(pi, 0.0), 1.0)
        if eta_minutes is not None:
            beyond = _truncate(values, h)
            kin = _kinematic(eta_minutes, m0)  # the trip home cannot end before m0
            values = [pi * k + (1 - pi) * b for k, b in zip(kin, beyond, strict=True)]
            kinematic = pi
        else:
            values = _rescale_inside(values, habit.cdf(h), pi, h)
    values = _truncate(values, m0)
    return ArrivalDistribution(
        _monotone(values),
        kinematic_mass=kinematic,
        min_minutes=m0,
        bound_mass=habit.cdf(m0) if m0 > 0 else 0.0,
    )


def _rescale_inside(values: list[float], inside: float, pi: float, h: float) -> list[float]:
    """CDF with mass ``pi`` within ``h`` minutes, keeping the shape inside and beyond.

    Without habit mass inside (``inside`` ~ 0) the ``pi`` share is spread evenly over
    the horizon; without habit mass beyond it, over the following day.
    """
    out = []
    for x, v in zip(GRID, values, strict=True):
        if x <= h:
            out.append(pi * (v / inside if inside > 1e-9 else x / h))
        elif inside < 1.0 - 1e-9:
            out.append(pi + (1 - pi) * (v - inside) / (1.0 - inside))
        else:
            out.append(pi + (1 - pi) * min((x - h) / DAY_MINUTES, 1.0))
    return out


# -------------------------------------------------------------------- the house
def first_arrival(dists: Iterable[Distribution]) -> ArrivalDistribution | None:
    """First of several independent arrivals."""
    items = list(dists)
    if not items:
        return None
    values = [1.0 - math.prod(1.0 - d.values[i] for d in items) for i in range(len(GRID))]
    return ArrivalDistribution(
        _monotone(values),
        kinematic_mass=max(getattr(d, "kinematic_mass", 0.0) for d in items),
        min_minutes=min(getattr(d, "min_minutes", 0.0) for d in items),
        bound_mass=max(getattr(d, "bound_mass", 0.0) for d in items),
    )


def at(now: datetime, minutes: float | None) -> datetime | None:
    return now + timedelta(minutes=minutes) if minutes is not None else None

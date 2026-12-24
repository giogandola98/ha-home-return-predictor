"""The habit distribution: the fixed-share ensemble of the nine experts (spec §4.4).

``F = sum_k w_k F_k`` with ``F_k = from_residuals(residuals(expert k), long_tail)``.
Because every ``F_k`` is a mixture of smoothed residuals plus the tail, ``F`` is one
mixture too: ``F = sum_i a_i C(r_i) + beta T`` where ``a_i`` collects the weight
residual ``i`` gets from every expert that holds it (the four departure experts and
the duration expert share a residual per past absence, the four clock experts one per
clock offset) and ``beta`` the tail shares. The served distribution smooths that one
mixture, with the residuals binned on a grid relative to their smoothing width
(``survival.bin_weighted``, < 5e-4 off the unbinned mix). ``probability`` gives the
same ``F(x)`` without the rest of the grid (the habit replay of the scoring and the
evaluation), ``expert_probabilities`` the unbinned ``F_k(x)`` whose log losses update
the weights when a routine absence closes (``expert_losses``).

Standard library only.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, tzinfo
from operator import mul
from typing import Any

from .base import AbsenceEpisode
from .daytype import day_type
from .experts import (
    EXPERTS,
    SHORT_MEMORY_HALF_LIFE_DAYS,
    PreparedHistory,
    Situation,
    prepare,
    residuals,
)
from .scoring import encode_served, landmarks
from .survival import (
    GRID,
    PSEUDO_WEIGHT,
    Distribution,
    _monotone,
    _residual_cdf,
    _residual_cdf_at,
    _smoothed_at,
    bin_weighted,
    from_residuals,
    tail_values,
)
from .types import Episode

LOGLOSS_EPS = 1e-4  # probabilities are clipped to [eps, 1 - eps] for the log loss
EQUAL_WEIGHTS: tuple[float, ...] = tuple(1.0 / len(EXPERTS) for _ in EXPERTS)

_DEPARTURE = [k for k, e in enumerate(EXPERTS) if e.view == "departure"]
_CLOCK = [k for k, e in enumerate(EXPERTS) if e.view == "clock"]
_DURATION = [k for k, e in enumerate(EXPERTS) if e.view == "duration"]


def _grid_index(minutes: float) -> tuple[int, float]:
    """(index ``i``, fraction) with ``GRID[i - 1] <= minutes < GRID[i]`` (``cdf``)."""
    i = bisect.bisect_right(GRID, minutes)
    x0, x1 = GRID[i - 1], GRID[i]
    return i, (minutes - x0) / (x1 - x0)


def _at(values_at: Any, minutes: float, last: float) -> float:
    """``Distribution.cdf`` from a function of the grid index (only two points)."""
    if minutes <= 0:
        return 0.0
    if minutes >= GRID[-1]:
        return last
    i, frac = _grid_index(minutes)
    y0 = values_at(i - 1)
    if frac == 0.0:
        return y0
    y1 = values_at(i)
    return y0 + (y1 - y0) * frac


class Habit:
    """The habit model of one history (episodes of every kind; ``x`` are ignored).

    Cheap to keep while the history does not change: the expert weights of an absence
    and the tail's arrival-time density are cached for it.
    """

    def __init__(
        self,
        episodes: Sequence[Episode],
        tz: tzinfo,
        short_memory_half_life_days: float = SHORT_MEMORY_HALF_LIFE_DAYS,
    ) -> None:
        self.tz = tz
        self.history: PreparedHistory = prepare(episodes, None, tz, short_memory_half_life_days)
        self._density: dict[tuple[Any, ...], list[float]] = {}

    def __len__(self) -> int:
        return len(self.history)

    # -------------------------------------------------------------------- tail
    def _tail(self, s: Situation, upto: int | None = None) -> list[float]:
        return tail_values(self.history, s, upto, self._density)

    # ------------------------------------------------------------ the mixture
    def _mixture(
        self, s: Situation, weights: Sequence[float]
    ) -> tuple[list[tuple[float, float]], float]:
        """The binned ``(residual, a_i)`` mixture and the tail share ``beta``.

        An expert's weight of a residual is the view's kernel times the day weight
        (day-aware) times the memory weight (short memory), so the four variants of a
        view are four sums over one pass: ``S[aware][short]``.
        """
        if len(weights) != len(EXPERTS):
            raise ValueError("one weight per expert")
        h = self.history
        d = s.elapsed_minutes
        now_ts = s.now.timestamp()
        dep, day, mem = h.absence_weights(s)
        dur, ret = h.dur, h.ret
        # departure view and duration: one residual per past absence longer than d
        risk = [i for i, x in enumerate(dur) if x > d and ret[i] <= now_ts]
        dep_k = [dep[i] for i in risk]
        dep_d = [day[i] for i in risk]
        dep_m = [mem[i] for i in risk]
        clock = h.clock_kernel(s)
        clk_k = [c[2] for c in clock]
        clk_d = [day[c[0]] for c in clock]
        clk_m = [mem[c[0]] for c in clock]
        totals = [0.0] * len(EXPERTS)
        for view, sums in (
            (_DEPARTURE, _slot_sums(dep_k, dep_d, dep_m)),
            (_CLOCK, _slot_sums(clk_k, clk_d, clk_m)),
        ):
            for k in view:
                e = EXPERTS[k]
                totals[k] = sums[e.day_aware][e.short_memory]
        for k in _DURATION:
            totals[k] = float(len(risk))
        share = [
            w / (t + PSEUDO_WEIGHT) if t > 0.0 else 0.0
            for w, t in zip(weights, totals, strict=True)
        ]
        beta = sum(
            w * PSEUDO_WEIGHT / (t + PSEUDO_WEIGHT) if t > 0.0 else w
            for w, t in zip(weights, totals, strict=True)
        )
        base = sum(share[k] for k in _DURATION)
        u0, u1, u2, u3 = _slot_shares(_DEPARTURE, share)
        rs = [dur[i] - d for i in risk]
        ws = [
            base + k * (u0 + dw * u1 + mw * (u2 + dw * u3))
            for k, dw, mw in zip(dep_k, dep_d, dep_m, strict=True)
        ]
        u0, u1, u2, u3 = _slot_shares(_CLOCK, share)
        rs += [c[1] for c in clock]
        ws += [
            k * (u0 + dw * u1 + mw * (u2 + dw * u3))
            for k, dw, mw in zip(clk_k, clk_d, clk_m, strict=True)
        ]
        return bin_weighted(rs, ws), beta

    def distribution(self, s: Situation, weights: Sequence[float]) -> Distribution:
        """The ensemble's CDF of the remaining minutes (the served habit distribution)."""
        binned, beta = self._mixture(s, weights)
        tail = self._tail(s)
        mass = sum(w for _, w in binned)
        if mass <= 0.0:
            return Distribution(_monotone(tail))
        smooth = _residual_cdf(binned)
        return Distribution(
            _monotone([mass * h + beta * t for h, t in zip(smooth, tail, strict=True)])
        )

    def probability(self, s: Situation, weights: Sequence[float], minutes: float) -> float:
        """``distribution(s, weights).cdf(minutes)`` computed at two grid points only."""
        return self.probabilities(s, weights, (minutes,))[0]

    def probabilities(
        self, s: Situation, weights: Sequence[float], minutes: Sequence[float]
    ) -> list[float]:
        """``distribution(s, weights).cdf(m)`` for each ``m`` of ``minutes``, from one
        mixture (two grid points per value): the horizon and the PIT of an arrival."""
        binned, beta = self._mixture(s, weights)
        mass = sum(w for _, w in binned)
        top = max(_grid_index(min(max(m, GRID[1]), GRID[-1] - 1e-9))[0] for m in minutes)
        tail = self._tail(s, upto=top)

        def value(j: int) -> float:
            if mass <= 0.0:
                return min(max(tail[j], 0.0), 1.0)
            v = mass * _residual_cdf_at(binned, j) + beta * tail[j]
            return min(max(v, 0.0), 1.0)

        out = []
        for m in minutes:
            last = value(len(GRID) - 1) if m >= GRID[-1] else 0.0
            out.append(_at(value, m, last))
        return out

    def expert_probabilities(self, s: Situation, minutes: float) -> list[float]:
        """``F_k(minutes)`` of every expert (unbinned ``from_residuals``), in EXPERTS order."""
        if minutes >= GRID[-1]:
            tail = Distribution(_monotone(self._tail(s)))
            return [
                from_residuals(residuals(e, self.history, s), tail).cdf(minutes) for e in EXPERTS
            ]
        i, _ = _grid_index(max(minutes, GRID[1]))
        tail = self._tail(s, upto=i)
        # The experts share their residuals: each one is smoothed once per grid point
        # and weighted per expert (the same terms as ``residuals`` +
        # ``_residual_cdf_at``, summed in another order).
        h = self.history
        d = s.elapsed_minutes
        now_ts = s.now.timestamp()
        dep, day, mem = h.absence_weights(s)
        risk = [k for k, x in enumerate(h.dur) if x > d and h.ret[k] <= now_ts]
        clock = h.clock_kernel(s)
        views = {
            "departure": (
                [h.dur[k] - d for k in risk],
                [dep[k] for k in risk],
                [day[k] for k in risk],
                [mem[k] for k in risk],
            ),
            "clock": (
                [c[1] for c in clock],
                [c[2] for c in clock],
                [day[c[0]] for c in clock],
                [mem[c[0]] for c in clock],
            ),
        }
        cdfs = {}
        for name, (rs, _, _, _) in views.items():
            both = [_smoothed_at(r, (i - 1, i)) for r in rs]
            cdfs[name] = {i - 1: [c[0] for c in both], i: [c[1] for c in both]}
        out = []
        for e in EXPERTS:
            if e.view == "duration":
                rs = views["departure"][0]
                ws = [1.0] * len(rs)
                at = cdfs["departure"]
            else:
                rs, kern, days, mems = views[e.view]
                ws = []
                for k0, dw, mw in zip(kern, days, mems, strict=True):
                    w = k0
                    if e.day_aware:
                        w *= dw
                    if e.short_memory:
                        w *= mw
                    ws.append(w)
                at = cdfs[e.view]
            weight = sum(w for w in ws if w > 0.0)

            def value(
                j: int,
                ws: list[float] = ws,
                at: dict[int, list[float]] = at,
                weight: float = weight,
            ) -> float:
                if weight <= 0.0:
                    return min(max(tail[j], 0.0), 1.0)
                acc = sum(w * c for w, c in zip(ws, at[j], strict=True) if w > 0.0)
                hj = min(max(acc / weight, 0.0), 1.0)
                v = (weight * hj + PSEUDO_WEIGHT * tail[j]) / (weight + PSEUDO_WEIGHT)
                return min(max(v, 0.0), 1.0)

            out.append(_at(value, minutes, 0.0))
        return out


def _slot_sums(
    kern: Sequence[float], day: Sequence[float], mem: Sequence[float]
) -> list[list[float]]:
    """``S[aware][short]`` = sum of kernel x (day if aware) x (memory if short)."""
    kd = list(map(mul, kern, day))
    return [[sum(kern), sum(map(mul, kern, mem))], [sum(kd), sum(map(mul, kd, mem))]]


def _slot_shares(view: Sequence[int], share: Sequence[float]) -> list[float]:
    """Shares of a view's variants as (plain, day, memory, day x memory)."""
    u = [0.0] * 4
    for k in view:
        e = EXPERTS[k]
        u[(2 if e.short_memory else 0) + (1 if e.day_aware else 0)] += share[k]
    return u


def _logloss(p: float, y: bool) -> float:
    q = min(max(p, LOGLOSS_EPS), 1.0 - LOGLOSS_EPS)
    return -math.log(q if y else 1.0 - q)


def expert_losses(
    habit: Habit, episode: Episode, horizon_min: float, step_min: int = 10
) -> tuple[list[float], int]:
    """Per-expert mean log loss over the landmarks of ``episode`` and their count.

    ``habit`` holds the history as it stood at the departure. The outcome at a
    landmark is "back within the horizon". ``([], 0)`` without a landmark.
    """
    marks = landmarks(episode.left_at, episode.returned_at, step_min)
    if not marks:
        return [], 0
    sums = [0.0] * len(EXPERTS)
    for t in marks:
        y = (episode.returned_at - t) <= timedelta(minutes=horizon_min)
        probs = habit.expert_probabilities(
            Situation(episode.left_at, t, episode.day_type), horizon_min
        )
        for k, p in enumerate(probs):
            sums[k] += _logloss(p, y)
    return [x / len(marks) for x in sums], len(marks)


def arrival_pits(
    habit: Habit, episode: Episode, weights: Sequence[float], step_min: int = 10
) -> bytes:
    """The PIT of ``episode``'s arrival at each of its landmarks (``scoring`` bytes):
    ``F_t(arrival - t)`` under ``habit`` (the history before the departure)."""
    out = []
    for t in landmarks(episode.left_at, episode.returned_at, step_min):
        s = Situation(episode.left_at, t, episode.day_type)
        out.append(habit.probability(s, weights, (episode.returned_at - t).total_seconds() / 60))
    return encode_served(out)


# --------------------------------------------------------- evaluation adapter
def to_episodes(
    absences: Iterable[AbsenceEpisode], tz: tzinfo, *, trip_hours: float
) -> list[Episode]:
    """Evaluation absences as episodes: trip by duration, day type from the weekday and
    the holiday flag (``scoring.to_absence`` keeps it)."""
    return [
        Episode(
            a.left_at,
            a.returned_at,
            "t" if a.duration_minutes > trip_hours * 60.0 else "e",
            day_type(a.left_at, tz, a.is_holiday),
            "m",
        )
        for a in absences
    ]


class EnsembleHabit:
    """The habit ensemble with fixed weights as an evaluation ``Predictor``.

    ``(history, left_at, now) -> F(horizon)``; ``history`` is the immutable tuple of
    ``AbsenceEpisode`` the replay passes (cached on its identity). The current
    absence's day type comes from its weekday (the replay has no holiday flag for it).
    """

    def __init__(
        self,
        *,
        tz: tzinfo,
        horizon_min: float,
        weights: Sequence[float] = EQUAL_WEIGHTS,
        trip_hours: float = 36.0,
        short_memory_half_life_days: float = SHORT_MEMORY_HALF_LIFE_DAYS,
    ) -> None:
        self.tz, self.horizon_min, self.trip_hours = tz, horizon_min, trip_hours
        self.short_memory_half_life_days = short_memory_half_life_days
        self.weights = tuple(weights)
        self._key: Any = None
        self._habit: Habit | None = None

    def habit(self, history: Sequence[AbsenceEpisode]) -> Habit:
        if self._habit is None or history is not self._key:
            self._habit = Habit(
                to_episodes(history, self.tz, trip_hours=self.trip_hours),
                self.tz,
                self.short_memory_half_life_days,
            )
            self._key = history
        return self._habit

    def __call__(
        self, history: Sequence[AbsenceEpisode], left_at: datetime, now: datetime
    ) -> float:
        s = Situation(left_at, now, day_type(left_at, self.tz))
        return self.habit(history).probability(s, self.weights, self.horizon_min)

    def probabilities(
        self,
        history: Sequence[AbsenceEpisode],
        left_at: datetime,
        now: datetime,
        minutes: Sequence[float],
    ) -> list[float]:
        """``F(m)`` for each ``m`` of ``minutes`` at ``now`` (the scoring's horizon and
        PIT, ``scoring._score``)."""
        s = Situation(left_at, now, day_type(left_at, self.tz))
        return self.habit(history).probabilities(s, self.weights, minutes)

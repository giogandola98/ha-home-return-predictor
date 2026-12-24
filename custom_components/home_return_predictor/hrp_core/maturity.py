"""Maturity (trust) from per-episode scores (spec section 4.7, decision D3).

maturity = the 20th percentile of ``Beta(1 + hits, 3 + false_alarms)`` over the last
``window`` scorable absences: "when it says *returning*, how often is it right, stated
cautiously". The window is counted in absences, and nothing here depends on the
calendar or on "now": holidays, trips, illness and outages leave it unchanged. It moves
only when a scorable absence closes. The records come from the habit replay of
``scoring``, which leaves trips and holidays out (routine absences only, no holiday
flag); served probabilities replace the replay where they were recorded.

The v0.4 prediction-log maturity is gone (0.5.0).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import tzinfo

from .alarms import DEFAULT_STEP_MIN, AlarmResult, alarm_runs
from .clock import observed_days as _observed_days
from .episodes import minutes_between
from .scoring import SERVED_SCALE, ScoreRecord, decode_served, landmarks, to_absence
from .types import Episode

MATURITY_QUANTILE = 0.2
PRIOR_HITS = 1.0  # Beta(1, 3): deliberately pessimistic
PRIOR_FALSE_ALARMS = 3.0
DEFAULT_WINDOW = 60  # scorable absences

_CF_MAX_ITER = 300
_CF_EPS = 1e-15
_CF_TINY = 1e-300
_BISECT_TOL = 1e-12


# ------------------------------------------------------------------ beta quantile
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _CF_TINY else _CF_TINY)
    h = d
    for m in range(1, _CF_MAX_ITER + 1):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > _CF_TINY else _CF_TINY)
            c = 1.0 + aa / c
            c = c if abs(c) > _CF_TINY else _CF_TINY
            delta = d * c
            h *= delta
        if abs(delta - 1.0) < _CF_EPS:
            break
    return h


def regularized_beta(x: float, a: float, b: float) -> float:
    """I_x(a, b), the CDF of ``Beta(a, b)`` at ``x``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def beta_quantile(q: float, a: float, b: float) -> float:
    """The ``q`` quantile of ``Beta(a, b)``, by bisection on ``regularized_beta``."""
    if not (0.0 <= q <= 1.0) or not (a > 0.0 and b > 0.0):  # also rejects NaN
        raise ValueError(f"beta_quantile needs 0 <= q <= 1 and a, b > 0 (got {q}, {a}, {b})")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > _BISECT_TOL:
        mid = 0.5 * (lo + hi)
        if regularized_beta(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ the report
@dataclass(frozen=True, slots=True)
class MaturityReport:
    maturity: float  # 0..1; gates "auto"
    coverage: float | None  # hits / scored absences; None before the first one
    hits: int
    false_alarms: int  # alarm runs before the window + early "on" horizons of hits
    scored_absences: int  # in the window (<= window)
    observed_days: int  # local dates with a routine departure (all history)
    median_lead_minutes: float | None
    brier_skill: float | None  # 1 - sum(habit Brier) / sum(baseline Brier), window
    # Window totals behind ``brier_skill`` (the v0.4 attribute names map onto them).
    scored_landmarks: int = 0  # landmarks of the scored absences
    habit_brier: float | None = None  # mean per landmark, habit replay
    baseline_brier: float | None = None  # mean per landmark, duration-only baseline
    episodes: int = 0  # routine episodes in the store (all history)
    # 1 - sum(served Brier) / sum(baseline Brier) over the records with served bytes
    served_brier_skill: float | None = None
    # share of the landmarks whose arrival came before the published q25 (~0.25)
    arrival_q25_coverage: float | None = None


MAX_EARLY_FALSE_ALARMS = 1  # per absence: each close moves maturity by a bounded step


def early_false_alarms(lead_min: float | None, horizon_min: float) -> int:
    """False alarm charged to a hit run that was "on" a full horizon too early.

    A hit run that was on ``lead`` minutes before the arrival spent ``lead - horizon``
    minutes saying "returning" when the return was not within the horizon. At least one
    full horizon of that (``lead >= 2 x horizon``) counts as one false alarm, at most
    one per absence, so an always-on alarm cannot reach "auto" (about 0.45-0.62 on the
    synthetic scenarios) and one very long absence moves maturity by < 0.02. A run that
    starts less than a horizon early costs nothing.

    Known hole: when *every* absence is shorter than ``2 x horizon`` (e.g. 91-179 min
    errands at horizon 90) an always-on alarm is never charged and reaches 0.93. In
    that regime "back within the horizon" is mostly true from the start. Charging from
    ``1.5 x horizon`` instead was measured and rejected: it costs the v0.4 habits up to
    0.18 maturity (sparse scenario) for 0.65 on the errands case.
    """
    if lead_min is None or horizon_min <= 0 or lead_min <= horizon_min:
        return 0
    return min(MAX_EARLY_FALSE_ALARMS, int((lead_min - horizon_min) // horizon_min))


def _alarms(
    record: ScoreRecord,
    episode: Episode,
    threshold: float,
    horizon_min: float,
    step_min: int,
    off_hysteresis: float,
) -> AlarmResult | None:
    data = record.served if record.served is not None else record.habit
    if data is None:
        return None
    probs = decode_served(data)
    marks = landmarks(episode.left_at, episode.returned_at, step_min)
    if len(probs) != len(marks):
        raise ValueError(
            f"record {record.index} has {len(probs)} probabilities for {len(marks)} landmarks"
        )
    mtr = [minutes_between(t, episode.returned_at) for t in marks]
    return alarm_runs(
        probs,
        [int(m <= horizon_min) for m in mtr],
        threshold,
        off_hysteresis,
        minutes_to_return=mtr,
    )


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def maturity(
    records: Sequence[ScoreRecord],
    episodes: Sequence[Episode],
    threshold: float,
    horizon_min: float,
    window: int = DEFAULT_WINDOW,
    *,
    tz: tzinfo,
    step_min: int = DEFAULT_STEP_MIN,
    off_hysteresis: float = 0.05,
) -> MaturityReport:
    """Maturity of one person from the score records of its routine episodes.

    A record is matched to its episode by ``index`` (departure epoch seconds); records
    without a routine episode are ignored. An absence is *scorable* when it is longer
    than the horizon and its record has probabilities: the served ones, else the habit
    replay (``ScoreRecord.habit``); a record with neither cannot be scored. The last
    ``window`` scorable absences (by departure) are scored with ``alarms.alarm_runs``
    at ``threshold``, plus ``early_false_alarms`` for hit runs that started more than a
    horizon early. No scorable absence: maturity 0 and coverage None.

    The off-hysteresis keeps a run alive through dips down to ``threshold -
    off_hysteresis``, so a model that *stays* on counts one run where a flickering one
    would count several false alarms. That reward for staying on is bounded: the dips
    must stay within the hysteresis band, and early "on" time costs at most one false
    alarm per absence (``early_false_alarms``).
    """
    routine = sorted((e for e in episodes if e.kind == "e"), key=lambda e: e.left_at)
    by_index = {int(e.left_at.timestamp()): e for e in routine}
    days = len(_observed_days([to_absence(e, tz) for e in routine], tz))

    scored: list[tuple[Episode, ScoreRecord]] = []
    for rec in {r.index: r for r in records}.values():  # one per episode, the last wins
        ep = by_index.get(rec.index)
        if ep is None or minutes_between(ep.left_at, ep.returned_at) <= horizon_min:
            continue
        if rec.served is None and rec.habit is None:
            continue
        scored.append((ep, rec))
    scored.sort(key=lambda pair: pair[0].left_at)
    scored = scored[-window:] if window > 0 else []

    hits = false_alarms = landmarks_n = 0
    leads: list[float] = []
    habit_sum = base_sum = served_sum = served_base = 0.0
    q_hits = q_n = 0
    for ep, rec in scored:
        res = _alarms(rec, ep, threshold, horizon_min, step_min, off_hysteresis)
        if res is None:  # no probabilities: filtered above, kept for safety
            continue
        false_alarms += res.false_alarms + early_false_alarms(res.lead_min, horizon_min)
        if res.hit:
            hits += 1
            if res.lead_min is not None:
                leads.append(res.lead_min)
        habit_sum += rec.habit_brier
        base_sum += rec.base_brier
        landmarks_n += rec.n
        if rec.served is not None:
            served_sum += _served_brier(rec, ep, horizon_min, step_min)
            served_base += rec.base_brier
        q_hits += rec.q25_hits
        q_n += rec.q25_n

    n = len(scored)
    if n == 0:
        return MaturityReport(0.0, None, 0, 0, 0, days, None, None, episodes=len(routine))
    value = beta_quantile(MATURITY_QUANTILE, PRIOR_HITS + hits, PRIOR_FALSE_ALARMS + false_alarms)
    skill = 1.0 - habit_sum / base_sum if base_sum > 1e-12 else None
    return MaturityReport(
        value,
        hits / n,
        hits,
        false_alarms,
        n,
        days,
        _median(leads),
        skill,
        scored_landmarks=landmarks_n,
        habit_brier=habit_sum / landmarks_n if landmarks_n else None,
        baseline_brier=base_sum / landmarks_n if landmarks_n else None,
        episodes=len(routine),
        served_brier_skill=1.0 - served_sum / served_base if served_base > 1e-12 else None,
        arrival_q25_coverage=q_hits / q_n if q_n else None,
    )


def _served_brier(rec: ScoreRecord, ep: Episode, horizon_min: float, step_min: int) -> float:
    """Sum of squared errors of the served bytes over the record's landmarks."""
    times = landmarks(ep.left_at, ep.returned_at, step_min)[-rec.n :] if rec.n else []
    served = rec.served or b""
    total = 0.0
    for t, b in zip(times, served, strict=False):
        y = 1.0 if minutes_between(t, ep.returned_at) <= horizon_min else 0.0
        total += (b / SERVED_SCALE - y) ** 2
    return total


RELIABILITY_BINS = 7


def reliability(
    records: Sequence[ScoreRecord],
    episodes: Sequence[Episode],
    horizon_min: float,
    step_min: int = DEFAULT_STEP_MIN,
    bins: int = RELIABILITY_BINS,
) -> dict[str, list[dict[str, float | int | None]]]:
    """Reliability tables of the records (diagnostics, spec §4.11): per equal-width bin
    of the probability, the landmarks in it, their mean probability and the share that
    returned within the horizon. ``served``: the probabilities shown; ``habit``: the
    habit replay. Only records of routine episodes count (trips and excluded absences
    are not scored).
    """
    routine = {int(e.left_at.timestamp()): e for e in episodes if e.kind == "e"}
    sums = {name: [[0, 0.0, 0] for _ in range(bins)] for name in ("served", "habit")}
    for rec in {r.index: r for r in records}.values():
        ep = routine.get(rec.index)
        if ep is None:
            continue
        marks = landmarks(ep.left_at, ep.returned_at, step_min)
        for name, data in (("served", rec.served), ("habit", rec.habit)):
            if not data:
                continue
            probs = decode_served(data)
            for t, p in zip(marks[-len(probs) :], probs, strict=False):
                k = min(int(p * bins), bins - 1)
                cell = sums[name][k]
                cell[0] += 1
                cell[1] += p
                cell[2] += minutes_between(t, ep.returned_at) <= horizon_min
    return {
        name: [
            {
                "lower": round(k / bins, 3),
                "upper": round((k + 1) / bins, 3),
                "n": n,
                "predicted": round(s / n, 3) if n else None,
                "observed": round(h / n, 3) if n else None,
            }
            for k, (n, s, h) in enumerate(cells)
        ]
        for name, cells in sums.items()
    }

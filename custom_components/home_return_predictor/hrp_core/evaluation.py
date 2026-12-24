"""Prequential (online) evaluation of return predictors and the reference baselines.

Protocol (spec section 5.1): the absences are replayed in time order. For every
scorable absence after a warm-up, a predictor sees only the absences (episodes and
trips) that *ended* before that absence's departure, and is asked every ``step_min``
minutes from the departure until the return for ``P(return within horizon_min)``.
Each answer is scored against what really happened. Trips (absences longer than the
trip threshold) are replayed too but returned with ``scored=False``.

A predictor is a pure function ``(history, left_at, now) -> P``. Predictors may cache
work derived from ``history`` between calls, but never anything that changes the
answer: the result must depend on the arguments alone.

Used by ``scripts/evaluate.py`` and the tests; not used by the integration.
"""

from __future__ import annotations

import bisect
import json
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from types import ModuleType
from typing import Any

from . import calibration as timing
from .alarms import alarm_runs
from .base import AbsenceEpisode, ModelConfig, ModelInput, PresenceTransition
from .baseline import (
    DEFAULT_HORIZON_MIN,
    DEFAULT_TRIP_HOURS,
    FALLBACK_P,
    DurationOnly,
    Predictor,
    _HistoryCache,
    checked_probability,
    is_trip,
    split_trips,
)
from .calibration import IDENTITY, LEVELS, PIT_SCALE, Calibration, fit_calibration
from .daytype import day_type
from .ensemble import Ensemble
from .episodes import MIN_HOME_STAY_MINUTES, EpisodeStore, build_episodes, minutes_between
from .experts import EXPERTS, Situation
from .habit import Habit, arrival_pits, expert_losses, to_episodes
from .maturity import DEFAULT_WINDOW
from .types import Episode as StoredEpisode

# ``Episode`` is the stored absence of the evaluation (``AbsenceEpisode``).
Episode = AbsenceEpisode

DEFAULT_WARMUP = 15
DEFAULT_STEP_MIN = 10.0
DEFAULT_THRESHOLD = 0.6
RELIABILITY_BINS = 7
LOGLOSS_EPS = 1e-4  # probabilities are clipped to [eps, 1 - eps] for the log loss


# --------------------------------------------------------------------------- replay
@dataclass(frozen=True)
class EpisodeResult:
    """Predictions made during one replayed absence."""

    episode: Episode
    scored: bool  # False for trips
    times: tuple[datetime, ...]
    outcomes: tuple[bool, ...]  # returned within the horizon of each time
    predictions: dict[str, tuple[float, ...]] = field(default_factory=dict)


def replay(
    episodes: Sequence[Episode],
    predictors: dict[str, Predictor],
    *,
    warmup: int = DEFAULT_WARMUP,
    step_min: float = DEFAULT_STEP_MIN,
    horizon_min: float = DEFAULT_HORIZON_MIN,
    trip_hours: float = DEFAULT_TRIP_HOURS,
) -> list[EpisodeResult]:
    """Prequential replay of ``episodes`` (scorable absences and trips, any order).

    The first ``warmup`` scorable absences are only learnt from. Every later absence
    is predicted at ``left_at + k * step_min`` (k >= 1) while before the return; the
    history handed to the predictors holds exactly the absences whose return is at or
    before that departure, oldest first.
    """
    ordered = sorted(episodes, key=lambda e: e.left_at)
    by_return = sorted(ordered, key=lambda e: e.returned_at)
    return_times = [e.returned_at for e in by_return]
    step = timedelta(minutes=step_min)
    results: list[EpisodeResult] = []
    seen_scorable = 0
    for ep in ordered:
        scored = not is_trip(ep, trip_hours)
        if seen_scorable < warmup:
            seen_scorable += scored
            continue
        seen_scorable += scored
        ended = by_return[: bisect.bisect_right(return_times, ep.left_at)]
        history = tuple(sorted(ended, key=lambda e: e.left_at))
        times: list[datetime] = []
        outcomes: list[bool] = []
        t = ep.left_at + step
        while t < ep.returned_at:
            times.append(t)
            outcomes.append(minutes_between(t, ep.returned_at) <= horizon_min)
            t += step
        preds = {
            name: tuple(
                checked_probability(name, fn(history, ep.left_at, now), now) for now in times
            )
            for name, fn in predictors.items()
        }
        results.append(EpisodeResult(ep, scored, tuple(times), tuple(outcomes), preds))
    return results


def observed_absences(timeline: Any, config: ModelConfig) -> list[Episode]:
    """Absences as the tracker reported them (episodes + trips, oldest first).

    Built from ``timeline.transitions`` with the integration's episode builder, never
    from the ground truth ``timeline.absences``.
    """
    built = build_episodes(timeline.transitions, config)
    return sorted([*built.episodes, *built.trips], key=lambda e: e.left_at)


# -------------------------------------------------------------------------- metrics
@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_predicted: float | None
    observed: float | None


@dataclass(frozen=True)
class Metrics:
    """Scores of one predictor over the scored absences of a replay."""

    name: str
    n_entries: int
    n_episodes: int
    brier: float  # per prediction entry
    brier_episode: float  # mean over absences of the per-absence Brier (weight 1 each)
    logloss: float
    logloss_episode: float
    hits: int  # returns caught: some p >= threshold within the horizon before them
    false_alarms: int  # runs of p >= threshold with no return within their horizon
    coverage: float  # hits / scored absences
    median_lead: float | None  # minutes from the start of the hitting alarm to the return
    alarm_precision: float | None  # share of entries with p >= threshold whose outcome is 1
    reliability: tuple[ReliabilityBin, ...]
    murphy_reliability: float  # reliability term of the Murphy decomposition


def _logloss(p: float, y: bool) -> float:
    q = min(max(p, LOGLOSS_EPS), 1.0 - LOGLOSS_EPS)
    return -math.log(q if y else 1.0 - q)


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0


def _alarms(
    result: EpisodeResult, probs: Sequence[float], threshold: float
) -> tuple[bool, int, float | None]:
    """(caught, false alarm runs, lead minutes) of one absence.

    Delegates to ``alarms.alarm_runs``, the single alarm rule (runs with the default
    off-hysteresis; a run holding an entry whose outcome is positive catches the
    return, one without is a false alarm).
    """
    res = alarm_runs(
        probs,
        [int(y) for y in result.outcomes],
        threshold,
        minutes_to_return=[minutes_between(t, result.episode.returned_at) for t in result.times],
    )
    return res.hit, res.false_alarms, res.lead_min


def reliability_table(
    pairs: Sequence[tuple[float, bool]], bins: int = RELIABILITY_BINS
) -> tuple[ReliabilityBin, ...]:
    """Equal-width reliability table on [0, 1] (the last bin includes 1)."""
    sums = [[0, 0.0, 0] for _ in range(bins)]
    for p, y in pairs:
        k = min(int(p * bins), bins - 1) if p > 0 else 0
        sums[k][0] += 1
        sums[k][1] += p
        sums[k][2] += y
    return tuple(
        ReliabilityBin(
            k / bins,
            (k + 1) / bins,
            n,
            (s / n) if n else None,
            (h / n) if n else None,
        )
        for k, (n, s, h) in enumerate(sums)
    )


def summarize(
    results: Iterable[EpisodeResult], name: str, threshold: float = DEFAULT_THRESHOLD
) -> Metrics:
    """Metrics of predictor ``name`` over the scored absences of ``results``."""
    pairs: list[tuple[float, bool]] = []
    ep_brier: list[float] = []
    ep_logloss: list[float] = []
    hits = false_alarms = n_eps = 0
    leads: list[float] = []
    for res in results:
        if not res.scored:
            continue
        probs = res.predictions[name]
        if not probs:
            continue  # shorter than one step: nothing was predicted, nothing to score
        n_eps += 1
        caught, false_runs, lead = _alarms(res, probs, threshold)
        hits += caught
        false_alarms += false_runs
        if lead is not None:
            leads.append(lead)
        ep_pairs = list(zip(probs, res.outcomes, strict=True))
        pairs += ep_pairs
        ep_brier.append(sum((p - y) ** 2 for p, y in ep_pairs) / len(ep_pairs))
        ep_logloss.append(sum(_logloss(p, y) for p, y in ep_pairs) / len(ep_pairs))
    n = len(pairs)
    alarm_outcomes = [y for p, y in pairs if p >= threshold]
    table = reliability_table(pairs)
    murphy = (
        sum(
            b.count * (b.mean_predicted - b.observed) ** 2
            for b in table
            if b.count and b.mean_predicted is not None and b.observed is not None
        )
        / n
        if n
        else math.nan
    )
    return Metrics(
        name=name,
        n_entries=n,
        n_episodes=n_eps,
        brier=sum((p - y) ** 2 for p, y in pairs) / n if n else math.nan,
        brier_episode=sum(ep_brier) / len(ep_brier) if ep_brier else math.nan,
        logloss=sum(_logloss(p, y) for p, y in pairs) / n if n else math.nan,
        logloss_episode=sum(ep_logloss) / len(ep_logloss) if ep_logloss else math.nan,
        hits=hits,
        false_alarms=false_alarms,
        coverage=hits / n_eps if n_eps else math.nan,
        median_lead=_median(leads),
        alarm_precision=sum(alarm_outcomes) / len(alarm_outcomes) if alarm_outcomes else None,
        reliability=table,
        murphy_reliability=murphy,
    )


def brier_skill(score: Metrics, reference: Metrics) -> float:
    """Brier skill score of ``score`` against ``reference`` (1 = perfect, 0 = same)."""
    if not reference.brier or math.isnan(reference.brier):
        return math.nan
    return 1.0 - score.brier / reference.brier


# ------------------------------------------------------------------------ baselines
class Climatology:
    """Share of all past prediction entries that saw a return within the horizon."""

    def __init__(
        self,
        *,
        horizon_min: float = DEFAULT_HORIZON_MIN,
        step_min: float = DEFAULT_STEP_MIN,
        trip_hours: float = DEFAULT_TRIP_HOURS,
    ) -> None:
        self.horizon_min, self.step_min, self.trip_hours = horizon_min, step_min, trip_hours
        self._cache = _HistoryCache(self._rate)

    def _rate(self, history: Sequence[Episode]) -> float:
        pos = total = 0
        for ep in split_trips(history, self.trip_hours)[0]:
            d = ep.duration_minutes
            k = 1
            while k * self.step_min < d:
                total += 1
                pos += d - k * self.step_min <= self.horizon_min
                k += 1
        return pos / total if total else FALLBACK_P

    def __call__(self, history: Sequence[Episode], left_at: datetime, now: datetime) -> float:
        return self._cache.get(history)


class HabitPrior:
    """The v0.4 habit prior (frozen copy passed in as ``prior_module``), habits only.

    Mirrors the v0.4 model: episodes and trips keyed separately, weekday of the
    departure, no holiday flag for the current absence, episodes older than
    10 half-lives dropped.
    """

    RETENTION_HALF_LIVES = 10.0

    def __init__(
        self,
        prior_module: ModuleType,
        *,
        tz: tzinfo | None,
        horizon_min: float = DEFAULT_HORIZON_MIN,
        half_life_days: float = 28.0,
        trip_hours: float = DEFAULT_TRIP_HOURS,
    ) -> None:
        self.prior, self.tz = prior_module, tz
        self.horizon_min, self.half_life_days, self.trip_hours = (
            horizon_min,
            half_life_days,
            trip_hours,
        )
        self._cache = _HistoryCache(self._keys)

    def _keys(self, history: Sequence[Episode], left_at: datetime) -> tuple[Any, Any]:
        cutoff = left_at - timedelta(days=self.RETENTION_HALF_LIVES * self.half_life_days)
        eps, trips = split_trips((e for e in history if e.left_at >= cutoff), self.trip_hours)
        return self.prior.episode_keys(eps, self.tz), self.prior.episode_keys(trips, self.tz)

    def __call__(self, history: Sequence[Episode], left_at: datetime, now: datetime) -> float:
        ep_keys, trip_keys = self._cache.get(history, left_at)
        ref = left_at.astimezone(self.tz) if self.tz is not None else left_at
        return self.prior.estimate_prior(
            ep_keys,
            trip_keys,
            now=now,
            left_at=left_at,
            minutes_away=max(minutes_between(left_at, now), 0.0),
            horizon_minutes=self.horizon_min,
            weekday=ref.weekday(),
            is_holiday=False,
            half_life_days=self.half_life_days,
            tz=self.tz,
        ).probability


class Homeward:
    """The production habit model as a predictor: the expert ensemble (``habit``).

    The weights are learnt as ``PersonModel`` learns them: equal shares, then one
    fixed-share update per routine absence of the history, in return order, from the
    experts' log losses at its landmarks (``habit.expert_losses``, the production
    10-min landmarks whatever the replay step). A pure function of the history: the
    updates are cached and extended while the replay's histories grow.

    The timing calibration (``calibration``) is learnt as ``PersonModel`` learns it:
    the PIT of each scorable routine absence at its production landmarks, under the
    habits and weights before it, the last ``window`` of them; the probability served
    is ``G(F(horizon))``.
    """

    def __init__(
        self,
        *,
        tz: tzinfo | None,
        horizon_min: float = DEFAULT_HORIZON_MIN,
        trip_hours: float = DEFAULT_TRIP_HOURS,
    ) -> None:
        self.tz = tz or UTC
        self.horizon_min, self.trip_hours = horizon_min, trip_hours
        self._done: list[tuple[datetime, datetime]] = []  # learnt absences, return order
        self._ensemble = Ensemble.equal(len(EXPERTS))
        self._pits: list[bytes] = []  # PIT bytes of the scorable ones, return order
        self.window = DEFAULT_WINDOW
        # Score the PITs even while the map is off (the timing table, CAL): a third of
        # the replay's time, so only when asked for
        self.track_pits = False
        self._cache = _HistoryCache(self._build)

    def _learn(self, episodes: list[StoredEpisode]) -> None:
        """Extend the weights with the routine absences not learnt yet."""
        ordered = sorted(episodes, key=lambda e: (e.returned_at, e.left_at))
        keys = [(e.left_at, e.returned_at) for e in ordered]
        if keys[: len(self._done)] != self._done:  # not an extension: start over
            self._done, self._ensemble, self._pits = [], Ensemble.equal(len(EXPERTS)), []
        for ep in ordered[len(self._done) :]:
            if ep.kind == "e":
                past = [e for e in ordered if e.returned_at <= ep.left_at]
                habit = Habit(past, self.tz)
                if (self.track_pits or timing.ENABLED) and minutes_between(
                    ep.left_at, ep.returned_at
                ) > self.horizon_min:
                    self._pits.append(arrival_pits(habit, ep, self._ensemble.weights))
                losses, n = expert_losses(habit, ep, self.horizon_min)
                if n:
                    self._ensemble.update(losses, n)
            self._done.append((ep.left_at, ep.returned_at))

    def _build(self, history: Sequence[Episode]) -> tuple[Habit, tuple[float, ...], Calibration]:
        episodes = to_episodes(history, self.tz, trip_hours=self.trip_hours)
        self._learn(episodes)
        calibration = fit_calibration(self._pits[-self.window :] if self.window > 0 else [])
        return Habit(episodes, self.tz), tuple(self._ensemble.weights), calibration

    def weights(self, history: Sequence[Episode]) -> tuple[float, ...]:
        """The ensemble weights after learning from ``history``."""
        return self._cache.get(history)[1]

    @property
    def pits(self) -> tuple[bytes, ...]:
        """The PIT bytes learnt so far (scorable routine absences, return order)."""
        return tuple(self._pits)

    def calibration(self, history: Sequence[Episode]) -> Calibration:
        """The timing calibration after learning from ``history``."""
        return self._cache.get(history)[2]

    def __call__(self, history: Sequence[Episode], left_at: datetime, now: datetime) -> float:
        habit, weights, calibration = self._cache.get(history)
        s = Situation(left_at, now, day_type(left_at, self.tz))
        return calibration(habit.probability(s, weights, self.horizon_min))


class Upgraded(Homeward):
    """Homeward on a store upgraded at ``cutoff`` from a release without learnt weights.

    Before ``cutoff`` it predicts at equal shares (the old release served something
    else; those absences are not compared). From ``cutoff`` on it learns as
    ``PersonModel`` does after the upgrade: the weights start equal, warm up over the
    last ``warmup`` routine absences stored before ``cutoff`` (0: none, the
    pre-0.6 behaviour), then learn every later absence as it closes.
    """

    def __init__(
        self,
        cutoff: datetime,
        *,
        warmup: int,
        tz: tzinfo | None,
        horizon_min: float = DEFAULT_HORIZON_MIN,
        trip_hours: float = DEFAULT_TRIP_HOURS,
    ) -> None:
        super().__init__(tz=tz, horizon_min=horizon_min, trip_hours=trip_hours)
        self.cutoff, self.warmup = cutoff, warmup
        self._cache = _HistoryCache(self._build_upgraded)

    def _learn_upgraded(self, episodes: list[StoredEpisode]) -> None:
        ordered = sorted(episodes, key=lambda e: (e.returned_at, e.left_at))
        before = [e for e in ordered if e.kind == "e" and e.left_at < self.cutoff]
        sequence = (before[-self.warmup :] if self.warmup > 0 else []) + [
            e for e in ordered if e.left_at >= self.cutoff
        ]
        keys = [(e.left_at, e.returned_at) for e in sequence]
        if keys[: len(self._done)] != self._done:  # not an extension: start over
            self._done, self._ensemble = [], Ensemble.equal(len(EXPERTS))
        for ep in sequence[len(self._done) :]:
            if ep.kind == "e":
                past = [e for e in ordered if e.returned_at <= ep.left_at]
                losses, n = expert_losses(Habit(past, self.tz), ep, self.horizon_min)
                if n:
                    self._ensemble.update(losses, n)
            self._done.append((ep.left_at, ep.returned_at))

    def _build_upgraded(
        self, history: Sequence[Episode], after_cutoff: bool
    ) -> tuple[Habit, tuple[float, ...], Calibration]:
        """The upgrade catch-up compares the weights only: no timing calibration."""
        episodes = to_episodes(history, self.tz, trip_hours=self.trip_hours)
        if not after_cutoff:
            equal = tuple(Ensemble.equal(len(EXPERTS)).weights)
            return Habit(episodes, self.tz), equal, IDENTITY
        self._learn_upgraded(episodes)
        return Habit(episodes, self.tz), tuple(self._ensemble.weights), IDENTITY

    def weights(  # type: ignore[override]
        self, history: Sequence[Episode], after_cutoff: bool = True
    ) -> tuple[float, ...]:
        return self._cache.get(history, after_cutoff)[1]

    def __call__(self, history: Sequence[Episode], left_at: datetime, now: datetime) -> float:
        habit, weights, _ = self._cache.get(history, left_at >= self.cutoff)
        s = Situation(left_at, now, day_type(left_at, self.tz))
        return habit.probability(s, weights, self.horizon_min)


def upgrade_cutoff(episodes: Sequence[Episode]) -> datetime:
    """The upgrade moment of the catch-up comparison: the middle of the stored span."""
    first = min(e.left_at for e in episodes)
    last = max(e.returned_at for e in episodes)
    return first + (last - first) / 2


SLOT_MIN = 15
SLOTS_PER_DAY = 24 * 60 // SLOT_MIN


class PreHeatKNN:
    """PreHeat-style K-nearest-days (Scott et al., UbiComp 2011).

    Each local day is a vector of 15-min slots (away = 1, sampled at the slot middle).
    Today's partial vector (midnight to now, current absence included) is compared by
    Hamming distance with the past days of the same class (Mon-Fri / Sat-Sun); the K
    nearest (ties: most recent) vote: P = share of them that were home in at least
    one slot whose middle falls within the horizon after now's time of day (the
    window may run into the next day).
    """

    def __init__(
        self,
        *,
        tz: tzinfo | None,
        k: int = 5,
        horizon_min: float = DEFAULT_HORIZON_MIN,
    ) -> None:
        self.tz = tz or UTC
        self.k, self.horizon_min = k, horizon_min
        self._cache = _HistoryCache(self._index)
        self._slot_memo: dict[date, tuple[float, ...]] = {}

    def _slots(self, day: date) -> tuple[float, ...]:
        """POSIX seconds of the slot middles of local ``day``.

        The grid runs in absolute time from local midnight, so it is strictly increasing
        on DST days too (there the last slots spill into, or stop short of, the next day).
        """
        out = self._slot_memo.get(day)
        if out is None:
            midnight = datetime(day.year, day.month, day.day, tzinfo=self.tz).timestamp()
            out = tuple(
                midnight + (k * SLOT_MIN + SLOT_MIN / 2.0) * 60.0 for k in range(SLOTS_PER_DAY)
            )
            self._slot_memo[day] = out
        return out

    def _vector(self, day: date, spans: Sequence[tuple[float, float]], upto: float) -> int:
        """Away bitmask of ``day`` (bit k = slot k) up to ``upto``, from sorted spans."""
        slots = self._slots(day)
        starts = [s[0] for s in spans]
        i = max(bisect.bisect_right(starts, slots[0]) - 1, 0)
        mask = 0
        for a, b in spans[i:]:
            if a > slots[-1] or a > upto:
                break
            lo = bisect.bisect_left(slots, a)
            hi = bisect.bisect_left(slots, min(b, upto + 1e-9))
            for k in range(lo, hi):
                mask |= 1 << k
        return mask

    def _index(self, history: Sequence[Episode], left_at: datetime) -> tuple[Any, ...]:
        """Per absence: the sorted spans and the vectors of the days known before it."""
        spans = sorted((e.left_at.timestamp(), e.returned_at.timestamp()) for e in history)
        if not spans:
            return spans, None, []
        first_day = history[0].left_at.astimezone(self.tz).date()
        left_day = left_at.astimezone(self.tz).date()
        dep = left_at.timestamp()
        vectors: list[tuple[date, int]] = []  # oldest first, days fully before the departure
        day = first_day
        while day < left_day:
            vectors.append((day, self._vector(day, spans, dep)))
            day += timedelta(days=1)
        return spans, left_day, vectors

    def __call__(self, history: Sequence[Episode], left_at: datetime, now: datetime) -> float:
        spans, left_day, vectors = self._cache.get(history, left_at)
        if left_day is None:
            return FALLBACK_P
        now_ts = now.timestamp()
        live = [*spans, (left_at.timestamp(), now_ts + 1.0)]
        today = now.astimezone(self.tz).date()
        vec = dict(vectors)
        day = left_day
        while day <= today:  # days touched by the current absence: known up to now
            vec[day] = self._vector(day, live, now_ts)
            day += timedelta(days=1)
        slots = self._slots(today)
        m = bisect.bisect_right(slots, now_ts)  # slots of today already lived
        known = (1 << m) - 1
        end_ts = now_ts + self.horizon_min * 60.0
        tomorrow = self._slots(today + timedelta(days=1))
        window = 0
        for j, ts in enumerate((*slots, *tomorrow)):
            if now_ts < ts <= end_ts:
                window |= 1 << j
        today_vec = vec[today]
        rest = today.weekday() >= 5
        cand: list[tuple[int, int, bool]] = []
        for d, v in vec.items():
            if d >= today or (d.weekday() >= 5) != rest:
                continue
            nxt = d + timedelta(days=1)
            if window >> SLOTS_PER_DAY:
                if nxt == today and (window >> SLOTS_PER_DAY) & ~known:
                    continue  # the next-day part of its window is not known yet
                v |= vec.get(nxt, 0) << SLOTS_PER_DAY
            dist = ((v ^ today_vec) & known).bit_count()
            cand.append((dist, -d.toordinal(), bool(window & ~v)))
        if not cand:
            return FALLBACK_P
        cand.sort()
        nearest = cand[: self.k]
        return sum(r for _, _, r in nearest) / len(nearest)


def baseline_predictors(
    prior_module: ModuleType,
    *,
    tz: tzinfo | None,
    horizon_min: float = DEFAULT_HORIZON_MIN,
    step_min: float = DEFAULT_STEP_MIN,
    trip_hours: float = DEFAULT_TRIP_HOURS,
    half_life_days: float = 28.0,
) -> dict[str, Predictor]:
    """The reference baselines of spec section 5.1 (fresh instances).

    ``prior_module``: the frozen v0.4 prior (``tests/model/legacy_prior.py``).
    """
    return {
        "homeward": Homeward(tz=tz, horizon_min=horizon_min, trip_hours=trip_hours),
        "climatology": Climatology(
            horizon_min=horizon_min, step_min=step_min, trip_hours=trip_hours
        ),
        "duration": DurationOnly(horizon_min=horizon_min, trip_hours=trip_hours),
        "v0.4": HabitPrior(
            prior_module,
            tz=tz,
            horizon_min=horizon_min,
            half_life_days=half_life_days,
            trip_hours=trip_hours,
        ),
        "preheat_knn": PreHeatKNN(tz=tz, horizon_min=horizon_min),
    }


# -------------------------------------------------------------------------- storage
LOCALTIME = Path("/etc/localtime")


def _localtime_zone_name() -> str | None:
    """IANA name from the ``/etc/localtime`` symlink target (None if not a zoneinfo link)."""
    try:
        target = str(LOCALTIME.resolve(strict=True))
    except OSError:
        return None
    marker = "zoneinfo/"
    return target.split(marker, 1)[1] if marker in target else None


def resolve_timezone(name: str | None = None, environ: dict[str, str] | None = None) -> tzinfo:
    """IANA timezone for a storage replay: ``name``, else ``$TZ``, else ``/etc/localtime``.

    A fixed UTC offset is never used (it would shift half the year by the DST hour).
    Raises ``ValueError`` when no IANA zone can be found.
    """
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    env = os.environ if environ is None else environ
    candidates = [
        ("--tz", name),
        ("TZ", (env.get("TZ") or "").lstrip(":") or None),
        ("/etc/localtime", _localtime_zone_name()),
    ]
    for source, zone in candidates:
        if not zone:
            continue
        try:
            return ZoneInfo(zone)
        except (ZoneInfoNotFoundError, ValueError) as err:
            if source == "--tz":
                raise ValueError(f"unknown timezone {zone!r}") from err
    raise ValueError("cannot find the local IANA timezone: pass --tz, e.g. --tz Europe/Rome")


def _episode(data: dict[str, Any]) -> Episode:
    return AbsenceEpisode(
        left_at=datetime.fromisoformat(data["left_at"]).astimezone(UTC),
        returned_at=datetime.fromisoformat(data["returned_at"]).astimezone(UTC),
        weekday=int(data["weekday"]),
        is_holiday=bool(data.get("is_holiday", False)),
    )


def load_storage(path: str | Path, tz: tzinfo | None = None) -> dict[str, list[Episode]]:
    """Absences (routine + trips, oldest first) per person of a storage export.

    Accepts the Home Assistant store file (``{"data": {"persons": ...}}``) or its
    ``data`` part. Schema 1 (v0.4) keeps them in ``persons.<id>.model.episodes`` and
    ``trips``; schema 3 (0.5.0 on) in the ``persons.<id>.episodes`` columns, where
    excluded absences (kind ``x``) are left out and the weekday and holiday flag are
    read in ``tz`` (UTC when None). ValueError on unreadable columns.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    data = doc.get("data", doc) if isinstance(doc, dict) else {}
    persons = data.get("persons")
    if not isinstance(persons, dict):
        raise ValueError("not a Home Return Predictor storage file (no 'persons')")
    zone = tz or UTC
    out: dict[str, list[Episode]] = {}
    for person, entry in persons.items():
        entry = entry or {}
        if "episodes" in entry:  # schema 3
            store = EpisodeStore.from_columns(entry["episodes"])
            eps = [_stored_episode(e, zone) for e in store.all() if e.kind != "x"]
        else:
            model = entry.get("model") or {}
            eps = [_episode(e) for e in (*model.get("episodes", []), *model.get("trips", []))]
        out[person] = sorted(eps, key=lambda e: e.left_at)
    return out


def _stored_episode(ep: StoredEpisode, tz: tzinfo) -> Episode:
    weekday = ep.left_at.astimezone(tz).weekday()
    return AbsenceEpisode(
        left_at=ep.left_at.astimezone(UTC),
        returned_at=ep.returned_at.astimezone(UTC),
        weekday=weekday,
        is_holiday=ep.day_type == "r" and weekday < 5,
    )


# ------------------------------------------------------- timing coverage (16b)
@dataclass
class TimingCoverage:
    """Landmarks whose arrival came before the habits' ``q_tau`` (``LEVELS``), raw and
    with the timing calibration in force (``Homeward``), over scorable absences."""

    landmarks: int = 0
    raw: tuple[float, ...] = (0.0,) * len(LEVELS)
    calibrated: tuple[float, ...] = (0.0,) * len(LEVELS)

    def coverage(self, calibrated: bool) -> list[float]:
        hits = self.calibrated if calibrated else self.raw
        return [h / self.landmarks if self.landmarks else math.nan for h in hits]

    def __add__(self, other: TimingCoverage) -> TimingCoverage:
        return TimingCoverage(
            self.landmarks + other.landmarks,
            tuple(a + b for a, b in zip(self.raw, other.raw, strict=True)),
            tuple(a + b for a, b in zip(self.calibrated, other.calibrated, strict=True)),
        )


def timing_coverage(homeward: Homeward, skip: int = DEFAULT_WARMUP) -> TimingCoverage:
    """Prequential coverage of a replayed ``Homeward``: each scorable absence's PITs
    against the calibration learnt from the ones before it (the first ``skip`` are
    only learnt from). A PIT byte on a level counts half, as ``calibration`` counts.
    The map is measured whether ``calibration.ENABLED`` is on or not."""
    pits = homeward.pits
    raw = [0.0] * len(LEVELS)
    cal_hits = [0.0] * len(LEVELS)
    n = 0
    for k, data in enumerate(pits):
        if k < skip:
            continue
        cal = fit_calibration(pits[max(k - homeward.window, 0) : k], enabled=True)
        for b in data:
            u = b / PIT_SCALE
            n += 1
            for j, tau in enumerate(LEVELS):
                raw[j] += 1.0 if u < tau else 0.5 if u == tau else 0.0
                g = cal(u)
                cal_hits[j] += 1.0 if g < tau else 0.5 if g == tau else 0.0
    return TimingCoverage(n, tuple(raw), tuple(cal_hits))


def timing_checks(total: TimingCoverage, scope: str = "pooled") -> list[Check]:
    """CAL (Task 16b): per level, the calibrated coverage is no further from the
    level than the raw one (no margin), pooled over the scenarios. A gate only while
    the calibration is served (``evaluate.py --calibration on``)."""
    out = []
    for tau, raw, cal in zip(LEVELS, total.coverage(False), total.coverage(True), strict=True):
        limit = abs(raw - tau)
        ok = total.landmarks > 0 and abs(cal - tau) <= limit
        out.append(Check("CAL", f"{scope} q{round(tau * 100)} cov", cal, raw, limit, ok))
    return out


# ------------------------------------------------------------- full model replay
def replay_full(
    timeline: Any,
    config: ModelConfig,
    *,
    step_minutes: float = DEFAULT_STEP_MIN,
    until_days: float | None = None,
    model: Any = None,
) -> list[Any]:
    """The production ``PersonModel`` (habits + GPS) driven over a synthetic timeline.

    ``synthetic.replay_online`` steps every ``step_minutes`` while away; the list holds
    its ``StepRecord`` (time, prediction, truth, GPS observation queued). Used for what
    the habit replay cannot see: the served distribution (A16) and the GPS calibration
    (A10, A11). ``model``: a ``PersonModel`` to drive (a fresh one by default).
    """
    from .model import PersonModel  # the runtime façade (imports this package's core)
    from .synthetic import DEFAULT_START, replay_online

    until = None
    if until_days is not None:
        until = datetime.combine(DEFAULT_START, datetime.min.time(), timeline.tz) + timedelta(
            days=until_days
        )
    person = model if model is not None else PersonModel(config)
    return list(
        replay_online(
            person,
            timeline,
            horizon_minutes=config.horizon_minutes,
            step_minutes=step_minutes,
            until=until,
        )
    )


# ------------------------------------------------------------ house replay (A12)
A12_TARGET, A12_TOLERANCE = 0.25, 0.08  # house q25 coverage 0.25 +- 0.08 (informative)
A12_RHO_TOLERANCE = 0.05  # (a) per seed: |learnt rho - true co-arrival rate|
A12_BRIER_MARGIN = 0.0  # (b) pooled: Brier(learnt rho) <= min(Brier(0), Brier(1)), no margin
A12_COLOCATION_LOOKBACK_MIN, A12_COLOCATION_PROBE_MIN = 10, 2


def _rate(joint: int, total: int) -> float:
    from .house import CoArrival

    return CoArrival(joint, total).rho()


@dataclass
class HouseReplay:
    """What a joint replay (``replay_house``) measured on the house."""

    # co-arrival: the learner's counts (first arrivals into the empty house, the pair
    # not co-located in the 10 min before) and the ground truth with the same definition
    # (the pair not on a shared trajectory) from the timelines
    co_joint: int = 0
    co_total: int = 0
    true_joint: int = 0
    true_total: int = 0
    # Brier of the house F(H) against "first arrival within H", on the same steps, for
    # the learnt rho, rho 0 and rho 1 (the co-located pairs the same for all three)
    brier_n: int = 0
    brier_sum: float = 0.0
    brier_zero_sum: float = 0.0
    brier_one_sum: float = 0.0
    # q25 coverage (informative): landmarks of empty periods with a q25 inside the grid
    landmarks: int = 0
    hits: int = 0  # ... whose first arrival came no later than the q25
    landmarks_independent: int = 0
    hits_independent: int = 0  # the same for rho 0 without co-location
    colocated_steps: int = 0  # steps with at least one co-located pair
    landmarks_persons: int = 0  # each person's own q25 against its own arrival
    hits_persons: int = 0

    @property
    def rho(self) -> float:
        """The learnt co-arrival share (the counts pooled when results are added)."""
        return _rate(self.co_joint, self.co_total)

    @property
    def true_rho(self) -> float:
        """The observed co-arrival rate of the timelines (no prior)."""
        return self.true_joint / self.true_total if self.true_total else math.nan

    @property
    def brier(self) -> float:
        return self.brier_sum / self.brier_n if self.brier_n else math.nan

    @property
    def brier_zero(self) -> float:
        return self.brier_zero_sum / self.brier_n if self.brier_n else math.nan

    @property
    def brier_one(self) -> float:
        return self.brier_one_sum / self.brier_n if self.brier_n else math.nan

    @property
    def coverage(self) -> float | None:
        return self.hits / self.landmarks if self.landmarks else None

    @property
    def coverage_independent(self) -> float | None:
        n = self.landmarks_independent
        return self.hits_independent / n if n else None

    @property
    def coverage_persons(self) -> float | None:
        n = self.landmarks_persons
        return self.hits_persons / n if n else None

    def __add__(self, other: HouseReplay) -> HouseReplay:
        return HouseReplay(
            **{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)}
        )


def replay_house(
    timelines: Sequence[Any],
    config: ModelConfig,
    *,
    step_minutes: float = DEFAULT_STEP_MIN,
    until_days: float | None = None,
    fix_lookback_minutes: float = 30.0,
) -> HouseReplay:
    """Several production ``PersonModel`` driven together; the house scored (A12).

    The transitions of all the persons are fed in time order. While the house is
    empty, every ``step_minutes`` from the moment it emptied (its landmarks, up to
    the trip clock), each person predicts (and queues GPS observations) as in
    ``synthetic.replay_online``; the house distribution is built from those with the
    co-arrival share learnt so far and the co-located pairs of the recent fixes, and
    scored (Brier of F(H) for the learnt rho, 0 and 1; q25 coverage, informative).
    At each first arrival into the empty house the learner observes as the
    integration does (skipped when the arriving person was co-located with another
    in the 10 min before, or left within 5 min of another), and the ground truth
    counts the same with the timelines' shared trajectories in place of the GPS.
    Persons are not stepped while someone is home (not needed for the house).
    """
    from .house import (
        CO_ARRIVAL_WINDOW_MINUTES,
        CoArrivalLearner,
        colocated_pairs,
        house_distribution,
        settled_until,
    )
    from .model import PersonModel
    from .synthetic import DEFAULT_START

    until = None
    if until_days is not None:
        tz = timelines[0].tz
        until = datetime.combine(DEFAULT_START, datetime.min.time(), tz) + timedelta(
            days=until_days
        )
    models = [PersonModel(config) for _ in timelines]
    events = sorted(
        (ts, leaving, i, ab)
        for i, tl in enumerate(timelines)
        for ab in tl.absences
        if until is None or ab.left_at < until
        for ts, leaving in ((ab.left_at, 1), (ab.returned_at, 0))
    )
    out = HouseReplay()
    learner = CoArrivalLearner()  # the integration's rule, on the models' closed absences

    def learn(now: datetime) -> None:
        since = learner.until
        rows = {
            str(j): [
                (e.left_at.timestamp(), e.returned_at.timestamp(), e.kind)
                for e in m.store.all()
                if since is None or e.returned_at.timestamp() > since
            ]
            for j, m in enumerate(models)
        }
        unclosed = (m.unclosed_since for m in models)
        learner.advance(
            rows, settled_until(now.timestamp(), (u.timestamp() if u else None for u in unclosed))
        )

    step = timedelta(minutes=step_minutes)
    lookback = timedelta(minutes=fix_lookback_minutes)
    window = timedelta(minutes=CO_ARRIVAL_WINDOW_MINUTES)
    horizon = config.horizon_minutes
    last_landmark = int(config.trip_absence_hours * 60.0 // step_minutes)
    n = len(timelines)
    away: dict[int, Any] = {}
    empty_since: datetime | None = None
    k = 0

    def pairs_at(t: datetime) -> set[frozenset[str]]:
        tracks = {
            str(j): timelines[j].recent_fixes(t, lookback, a.left_at) for j, a in away.items()
        }
        return colocated_pairs(tracks, t, max_accuracy_m=config.max_fix_accuracy_m)

    for ts, leaving, i, ab in events:
        while empty_since is not None and k < last_landmark:
            t = empty_since + (k + 1) * step
            if t >= ts:
                break
            k += 1
            dists = {}
            for j, a in away.items():
                fixes = timelines[j].recent_fixes(t, lookback, a.left_at)
                inp = ModelInput(now=t, is_home=False, left_at=a.left_at, fixes=fixes)
                pred = models[j].predict(inp)
                models[j].observe_gps(inp, pred)
                models[j].resolve(t, False)
                dists[str(j)] = pred.distribution
                own = pred.distribution.quantile(0.25)
                if own is not None:
                    out.landmarks_persons += 1
                    out.hits_persons += a.returned_at <= t + timedelta(minutes=own)
            pairs = pairs_at(t)
            learner.seen_together(pairs, t.timestamp())
            out.colocated_steps += bool(pairs)
            first = min(a.returned_at for a in away.values())
            outcome = float(first <= t + timedelta(minutes=horizon))
            learnt = house_distribution(dists, learner.co.rho(), pairs)
            out.brier_n += 1
            out.brier_sum += (learnt.cdf(horizon) - outcome) ** 2
            zero, one = (house_distribution(dists, r, pairs).cdf(horizon) for r in (0.0, 1.0))
            out.brier_zero_sum += (zero - outcome) ** 2
            out.brier_one_sum += (one - outcome) ** 2
            for dist, independent in ((learnt, False), (house_distribution(dists, 0.0), True)):
                q25 = dist.quantile(0.25)
                if q25 is None:
                    continue
                hit = first <= t + timedelta(minutes=q25)
                if independent:
                    out.landmarks_independent += 1
                    out.hits_independent += hit
                else:
                    out.landmarks += 1
                    out.hits += hit
        if leaving:
            models[i].observe_transition(PresenceTransition(ts, False))
            away[i] = ab
            if len(away) == n:
                empty_since, k = ts, 0
            learn(ts)
            continue
        if len(away) == n and n > 1:  # the first arrival into the empty house
            others = {j: a for j, a in away.items() if j != i}
            for m in range(0, A12_COLOCATION_LOOKBACK_MIN + 1, A12_COLOCATION_PROBE_MIN):
                at = ts - timedelta(minutes=m)  # the GPS the integration saw meanwhile
                learner.seen_together(pairs_at(at), at.timestamp())
            shared = ab.seed is not None and any(a.seed == ab.seed for a in others.values())
            if not shared:  # the truth: the same definition on the timelines
                out.true_total += 1
                out.true_joint += any(abs(a.returned_at - ts) <= window for a in others.values())
        models[i].observe_transition(PresenceTransition(ts, True))
        models[i].resolve(ts + timedelta(minutes=MIN_HOME_STAY_MINUTES), True)
        away.pop(i, None)
        empty_since = None
        learn(ts)
    if events:
        learn(events[-1][0] + timedelta(days=1))
    out.co_joint, out.co_total = learner.co.joint, learner.co.total
    return out


def house_checks(results: Sequence[tuple[int, HouseReplay]], scope: str = "couple") -> list[Check]:
    """A12 as ruled (fix rounds 1-2), on the synthetic couple: (a) per seed, the learnt rho
    within ``A12_RHO_TOLERANCE`` of the true co-arrival rate of the timelines; (b)
    pooled, the Brier of the house F(H) with the learnt rho no worse than the better of
    rho 0 and rho 1 (``A12_BRIER_MARGIN`` = 0, fix round 2). The q25 coverage and the literal band
    (``a12_literal``) are informative."""
    checks = []
    total = HouseReplay()
    for seed, r in results:
        total = total + r
        ok = r.co_total > 0 and r.true_total > 0
        gap = abs(r.rho - r.true_rho) if ok else math.nan
        checks.append(
            Check(
                "A12",
                f"{scope} seed {seed} rho",
                r.rho,
                r.true_rho,
                A12_RHO_TOLERANCE,
                ok and gap <= A12_RHO_TOLERANCE,
            )
        )
    best = min(total.brier_zero, total.brier_one)
    ok = total.brier_n > 0 and total.brier <= best + A12_BRIER_MARGIN
    limit = best + A12_BRIER_MARGIN
    checks.append(Check("A12", f"{scope} Brier F(H)", total.brier, best, limit, ok))
    return checks


def a12_literal(result: HouseReplay) -> tuple[float | None, bool]:
    """The house q25 coverage and whether it is within ``A12_TARGET +- A12_TOLERANCE``."""
    cov = result.coverage
    return cov, cov is not None and abs(cov - A12_TARGET) <= A12_TOLERANCE


# ------------------------------------------------------------ acceptance (§5.4)
A1_FACTOR, A1_FLOOR = 1.02, 0.002  # per scenario: <= max(1.02 x v0.4, v0.4 + 0.002)
A2_FACTOR = 0.95  # pooled over the scenarios
A3_FACTOR = 1.25  # return_shift, weeks 7-12 after the change
# Reliability bins with >= 100 entries: |p - o| <= max(0.10, v0.4's gap in the same bin
# + 0.01) on the synthetic scenarios (their returns are more regular than any smoothed
# habit says); on a real store the Murphy reliability must not exceed v0.4's.
A5_MIN_COUNT, A5_MAX_GAP, A5_REF_MARGIN = 100, 0.10, 0.01
SERVED, REFERENCE = "homeward", "v0.4"


@dataclass(frozen=True)
class Check:
    """One acceptance criterion on one scope (a scenario, ``pooled`` or a bin)."""

    id: str
    scope: str
    value: float
    reference: float  # v0.4 Brier for A1-A3, the observed frequency for A5
    limit: float
    ok: bool


def a3_window(tz: tzinfo) -> tuple[datetime, datetime]:
    """Departures in weeks 7-12 after the return_shift change (local midnight)."""
    from .synthetic import DEFAULT_START, SHIFT_DAY

    start = datetime.combine(DEFAULT_START, datetime.min.time(), tz) + timedelta(days=SHIFT_DAY)
    return start + timedelta(weeks=6), start + timedelta(weeks=12)


def _brier(results: Iterable[EpisodeResult], name: str) -> float:
    return summarize(results, name).brier


def acceptance(
    per_scenario: dict[str, list[EpisodeResult]], tz: tzinfo | None = None
) -> list[Check]:
    """A1, A2, A3 and A5 of the spec on habit replays (``homeward`` against ``v0.4``).

    ``per_scenario`` maps a scenario name to its results (all seeds pooled). A3 is
    checked when ``return_shift`` is among them (``tz``: its timezone, the synthetic
    default when None).
    """
    checks: list[Check] = []
    pooled: list[EpisodeResult] = []
    for name, results in per_scenario.items():
        pooled += results
        ours, ref = _brier(results, SERVED), _brier(results, REFERENCE)
        limit = max(A1_FACTOR * ref, ref + A1_FLOOR)
        checks.append(Check("A1", name, ours, ref, limit, ours <= limit))
    ours, ref = _brier(pooled, SERVED), _brier(pooled, REFERENCE)
    checks.append(Check("A2", "pooled", ours, ref, A2_FACTOR * ref, ours <= A2_FACTOR * ref))
    if "return_shift" in per_scenario:
        from .synthetic import DEFAULT_TZ

        lo, hi = a3_window(tz or DEFAULT_TZ)
        late = [r for r in per_scenario["return_shift"] if lo <= r.episode.left_at < hi]
        ours, ref = _brier(late, SERVED), _brier(late, REFERENCE)
        checks.append(
            Check("A3", "return_shift", ours, ref, A3_FACTOR * ref, ours <= A3_FACTOR * ref)
        )
    reference = summarize(pooled, REFERENCE).reliability
    for b, r in zip(summarize(pooled, SERVED).reliability, reference, strict=True):
        if b.count < A5_MIN_COUNT or b.mean_predicted is None or b.observed is None:
            continue
        gap = abs(b.mean_predicted - b.observed)
        limit = A5_MAX_GAP
        if r.count >= A5_MIN_COUNT and r.mean_predicted is not None and r.observed is not None:
            limit = max(A5_MAX_GAP, abs(r.mean_predicted - r.observed) + A5_REF_MARGIN)
        scope = f"[{b.lower:.2f},{b.upper:.2f})"
        checks.append(Check("A5", scope, b.mean_predicted, b.observed, limit, gap <= limit))
    return checks


def storage_checks(pooled: Sequence[EpisodeResult]) -> list[Check]:
    """A5 on a real store: homeward's Murphy reliability is at most v0.4's."""
    ours = summarize(pooled, SERVED).murphy_reliability
    ref = summarize(pooled, REFERENCE).murphy_reliability
    return [Check("A5", "murphy (real)", ours, ref, ref, ours <= ref)]

"""``PersonModel``: the per-person façade used by the coordinator (spec section 4.2).

It owns everything learnt about one person:

- the permanent episode store (``episodes.EpisodeStore``, schema v3, never pruned by
  age): the single source of truth, appended when an absence closes;
- the presence state of the absence in progress (start, departure holiday flag, and
  the arrival waiting for the home-blip rule);
- the open-absence buffer: the probability served at each 10-min landmark of the
  absence in progress (one byte each, ``MISSING`` while not sampled);
- the score records of the last ``window`` scorable absences (``scoring``) and the
  maturity computed from them (``maturity``);
- the habit ensemble (``habit.Habit`` over the store, ``ensemble.Ensemble`` weights
  updated when a routine absence closes) and the GPS calibration
  (``gps_calibration.GpsCalibration``: per-cell offset-logistic intercepts).

``predict`` serves one distribution (spec §4.1): the habit distribution, mapped by the
person's timing calibration (``calibration``, learnt from the PITs of the window's
records), with the GPS evidence applied on it (``survival.apply_evidence``). The
probability is its value at the horizon, the ETA its median.

Two change counters tell the caller what to persist: ``version`` moves on durable
changes (transitions, closed absences, merged history, rescoring, reset) and
``buffer_version`` on the open-absence buffer and pending GPS observations (flushed
by the caller's timer).

Persisted block (:meth:`to_dict`, merged into the schema-v3 person block)::

    "episodes": {...},                      # EpisodeStore columns
    "absence": {"is_home": false, "since": 1798000000, "holiday": false,
                "arrival": [arrived, left, holiday] | null},
    "scores": {"h": 90, "hv": 2, "th": 36, "sm": 30, "i": [...], "n": [...], "hb": [...],
               "bb": [...], "hp": ["base64", ...], "p": ["base64" | null, ...],
               "qh": [...], "qn": [...], "u": ["base64" | null, ...]},
    "ensemble": {"w": [9 floats]},
    "gps": {"cells": {...}, "pending": [...], "segments": {...}, "h": 90, "warm": false},
    "open": {"t0": 1798000000, "p": "base64", "q": [25, -1, ...]} | null

``scores`` holds the last ``window`` scorable records only (habit replay bytes ``hp``
and served bytes ``p``, same encoding; ``qh``/``qn`` the q25 coverage counts, missing
in a 0.5.0 store; ``u`` the PIT bytes of the arrival, 0.8.0, missing before: those
records are replayed for the PIT only, which then comes from the current weights,
and keep everything else); ``h`` is the horizon they were scored for,
``hv``/``th``/``sm`` the habit model version, trip clock and short-memory half-life
of the habit replay (``sm`` is missing before 0.9.0: the default 30 days). A
different horizon at load drops them (served bytes included) and the habit replay
rebuilds them; a different ``hv``/``th``/``sm`` (a 0.5.0 store has ``hl`` and no ``hv``) rebuilds
only the habit side. ``ensemble`` is missing in a 0.5.0 store, and an invalid block
is ignored: the weights are then learnt again at the next rescore, from equal shares
over the last ``WARMUP_ABSENCES`` stored routine absences. ``gps.h`` is the horizon of the
pending observations and segments (dropped on a change; the cells are kept);
``gps.warm`` is true while the cells still wait for the recorder history (a person
migrated from v0.4 has no ``gps`` block at all, and a 0.6.0 block has LR counts and
no ``cells``: same meaning). Standard library only.
"""

from __future__ import annotations

import base64
import binascii
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from . import calibration as timing
from .alarms import DEFAULT_STEP_MIN
from .base import ModelConfig, ModelInput, PositionFix, Prediction, PresenceTransition
from .baseline import Predictor
from .calibration import Calibration, fit_calibration
from .daytype import day_type
from .ensemble import Ensemble
from .episodes import (
    MIN_HOME_STAY_MINUTES,
    EpisodeStore,
    build_episodes,
    minutes_between,
    to_local,
    to_utc,
)
from .evidence import (
    P_MAX,
    P_MIN,
    compute_evidence,
    min_travel_minutes,
    position_eta_minutes,
)
from .experts import EXPERTS, SHORT_MEMORY_HALF_LIFE_DAYS, Situation
from .gps_calibration import (
    GpsCalibration,
    WarmSample,
    cell_of,
    cells_readable,
    habit_offset,
    posterior,
)
from .habit import EnsembleHabit, Habit, expert_losses
from .maturity import DEFAULT_WINDOW, MaturityReport, maturity, reliability
from .scoring import (
    SERVED_SCALE,
    ScoreRecord,
    landmarks,
    replay_scores,
    score_episode,
)
from .survival import apply_evidence
from .types import Episode

_LOGGER = logging.getLogger(__name__)

STEP_MIN = DEFAULT_STEP_MIN
MISSING = 255  # open buffer: landmark not sampled (restart, outage); > SERVED_SCALE
# The "returning" off-hysteresis of the integration: keep equal to
# const.RETURNING_OFF_HYSTERESIS (hrp_core cannot import the integration's const).
OFF_HYSTERESIS = 0.05
# Version of the habit model behind the stored habit bytes (``scores.hv``): 2 = the
# expert ensemble (0.6.0); 0.5.0 stored v0.4-prior bytes without the key.
HABIT_VERSION = 2
# Habit-key entries written by a later release than the bytes: the value they had
HABIT_KEY_DEFAULTS: dict[str, float] = {"sm": SHORT_MEMORY_HALF_LIFE_DAYS}
ACTIVE_MODEL = "ensemble"
# A store without learnt weights (0.5.0, v0.4) replays the weight updates over its last
# WARMUP_ABSENCES routine absences (equal start, oldest first) instead of starting at
# equal shares: ~0.5 s CPU each at 2000 stored episodes.
WARMUP_ABSENCES = 60
FUSION = "bayes"  # the GPS likelihood ratio on the habit odds, applied as pi
GPS_NONE = "none"  # reason["gps"] without any fix: habits only (router-based presence)
# An open absence is on a trip once it lasts the trip hours, or once the feasibility
# bound (at the time of the last fix) puts home further than this (spec §4.5). Past the
# trip hours no landmarks are recorded; on a trip by the bound alone they are.
ON_TRIP_FEASIBILITY_MINUTES = 6 * 60.0


def shift_label(local_hour: int) -> str:
    """Descriptive label of a departure hour."""
    if 4 <= local_hour < 10:
        return "morning"
    if 10 <= local_hour < 16:
        return "afternoon"
    if 16 <= local_hour < 22:
        return "evening"
    return "night"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: Any) -> bytes:
    if not isinstance(text, str):
        raise ValueError("not a base64 string")
    try:
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as err:
        raise ValueError(f"bad base64: {err}") from err


def _epoch(value: datetime | None) -> int | None:
    return int(value.timestamp()) if value is not None else None


def _from_epoch(value: Any) -> datetime | None:
    if value is None or isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return datetime.fromtimestamp(value, UTC)
    except (OverflowError, OSError, ValueError):
        return None


@dataclass(frozen=True)
class RescoreJob:
    """What a replay of the window needs, copied from the model (``rescore_job``).

    ``run_rescore`` works on it alone, so the integration runs it without holding any
    lock; ``apply_rescore`` takes the result only if the store did not change since.
    """

    episodes: tuple[Episode, ...]  # the store, in departure order
    weights: tuple[float, ...]
    targets: frozenset[int]  # records to build (``ScoreRecord.index``)
    kept: frozenset[int]  # records of the window kept as they are
    served: dict[int, ScoreRecord]  # old records whose served bytes carry over
    warmup: int  # routine absences to learn the weights from (0: keep them)
    full: bool  # every record of the window rebuilt (a full replay owed is then done)
    store_version: int
    tz: tzinfo
    horizon: float
    trip_hours: float
    short_memory: float = SHORT_MEMORY_HALF_LIFE_DAYS  # half-life of the short-memory experts
    # GPS warm-up: recorded observations waiting for their habit offset, with the day
    # type of their absence (None: no GPS warm-up owed)
    gps_samples: tuple[tuple[WarmSample, str], ...] | None = None
    # PIT bytes of the kept records: with the rebuilt ones, the timing calibration the
    # GPS warm-up offsets are taken on (as live, ``predict``)
    kept_pits: tuple[bytes | None, ...] = ()
    # Records replayed only for their missing PIT (an older store, habit side current):
    # everything but the PIT is kept from them (the PIT comes at the current weights)
    pit_only: dict[int, ScoreRecord] = field(default_factory=dict)


@dataclass(frozen=True)
class RescoreResult:
    records: tuple[ScoreRecord, ...]
    weights: tuple[float, ...] | None  # learnt by the warm-up, else None
    gps: tuple[tuple[str, float, bool], ...] | None = None  # (cell, z, returned)


def _habit_scorer(job: RescoreJob, weights: Sequence[float]) -> EnsembleHabit:
    return EnsembleHabit(
        tz=job.tz,
        horizon_min=job.horizon,
        weights=weights,
        trip_hours=job.trip_hours,
        short_memory_half_life_days=job.short_memory,
    )


def run_rescore(job: RescoreJob) -> RescoreResult:
    """The replay of a ``RescoreJob`` (pure: any thread, no lock).

    With a warm-up, the last ``warmup`` routine absences are replayed in return order
    from equal weights, as they would have been learnt live: each is scored with the
    weights before it (if it is a target), then the weights learn from it. The other
    targets are replayed at the resulting weights.
    """
    store = EpisodeStore(job.episodes)
    records: dict[int, ScoreRecord] = {}
    weights: tuple[float, ...] | None = None
    usable = [e for e in job.episodes if e.kind != "x"]
    if job.warmup > 0:
        ensemble = Ensemble.equal(len(EXPERTS))
        routine = sorted(
            (e for e in usable if e.kind == "e"), key=lambda e: (e.returned_at, e.left_at)
        )
        for ep in routine[-job.warmup :]:
            history = [e for e in usable if e.returned_at <= ep.left_at]
            index = int(ep.left_at.timestamp())
            if index in job.targets and index not in records:
                scorer = _habit_scorer(job, ensemble.weights)
                records[index] = score_episode(history, ep, scorer, None, job.horizon, tz=job.tz)
            losses, n = expert_losses(
                Habit(history, job.tz, job.short_memory), ep, job.horizon, STEP_MIN
            )
            if n:
                ensemble.update(losses, n)
        weights = tuple(ensemble.weights)
    missing = job.targets - set(records)
    if missing:
        scorer = _habit_scorer(job, weights or job.weights)
        for rec in replay_scores(store, scorer, job.horizon, tz=job.tz, only=missing):
            records[rec.index] = rec
    out = []
    for index in sorted(records):
        rec = records[index]
        stale = job.pit_only.get(index)
        if stale is not None and stale.habit is not None and len(stale.habit) == rec.n:
            out.append(replace(stale, pit=rec.pit))
            continue
        old = job.served.get(index)
        if old is not None and old.served is not None and len(old.served) == rec.n:
            rec = replace(rec, served=old.served, q25_hits=old.q25_hits, q25_n=old.q25_n)
        out.append(rec)
    gps = None
    if job.gps_samples is not None:
        calibration = fit_calibration([*job.kept_pits, *(r.pit for r in out)])
        gps = _gps_offsets(job, usable, weights or job.weights, calibration)
    return RescoreResult(tuple(out), weights, gps)


def _gps_offsets(
    job: RescoreJob,
    usable: Sequence[Episode],
    weights: Sequence[float],
    calibration: Calibration,
) -> tuple[tuple[str, float, bool], ...]:
    """The habit offset of each recorded GPS observation of ``job`` (GPS warm-up).

    As live: the calibrated habits of the absences that returned before the observed
    one, at the job's weights, at the observation time.
    """
    assert job.gps_samples is not None
    out: list[tuple[str, float, bool]] = []
    habits: dict[datetime, Habit] = {}
    for (cell, left_at, ts, returned), kind_of_day in job.gps_samples:
        habit = habits.get(left_at)
        if habit is None:
            habit = Habit([e for e in usable if e.returned_at <= left_at], job.tz, job.short_memory)
            habits[left_at] = habit
        s = Situation(left_at, ts, kind_of_day)
        dist = calibration.apply(habit.distribution(s, weights))
        out.append((cell, habit_offset(dist.cdf(job.horizon)), returned))
    return tuple(out)


class PersonModel:
    """Per-person model on the permanent episode store (see the module docstring)."""

    def __init__(self, config: ModelConfig | None = None, window: int = DEFAULT_WINDOW) -> None:
        self.config = config or ModelConfig()
        self.window = window
        self.version = 0
        self.buffer_version = 0
        self._store_version = 0
        self._init_state()

    def _init_state(self) -> None:
        """Everything learnt or observed, at its empty default (``__init__``, ``reset``)."""
        self._gps = GpsCalibration()
        self._ensemble = Ensemble.equal(len(EXPERTS))
        self._store = EpisodeStore()
        self._is_home: bool | None = None
        self._away_since: datetime | None = None
        self._away_holiday = False
        # Arrival waiting MIN_HOME_STAY_MINUTES (a quick new departure continues the
        # absence): (arrived_at, left_at, departure holiday flag).
        self._arrival: tuple[datetime, datetime, bool] | None = None
        self._open = bytearray()  # served bytes of the absence in progress
        self._open_q: list[int] = []  # published q25 (minutes) per landmark, -1 if none
        self._records: dict[int, ScoreRecord] = {}  # last `window` scorable, by index
        # Records of the excluded absences (``exclude``), by index: put back as they
        # were by ``include`` (persisted as ``scores.x``).
        self._stash: dict[int, ScoreRecord] = {}
        self._habit: Predictor | None = None  # habit replay predictor (current weights)
        self._habit_model: tuple[int, Habit] | None = None  # by store version
        # A stored person without a ``gps`` block (migrated from v0.4, D2): its counts
        # must be learnt from the recorder history even if live observations come
        # first. (A model with no observation at all is warmed anyway.)
        self._gps_warm_pending = False
        # GPS warm-up sampled from the recorder, waiting for its offsets (``rescore``).
        self._gps_samples: tuple[tuple[WarmSample, str], ...] | None = None
        # Stored habit bytes were replayed with another habit configuration.
        self._habit_stale = False
        # Stored without learnt weights (0.5.0, v0.4): warm them up at the next rescore.
        self._needs_warmup = False
        self._records_version = 0
        self._columns: tuple[int, dict[str, Any]] | None = None
        self._maturity: tuple[tuple[Any, ...], MaturityReport] | None = None
        self._calibration: tuple[int, Calibration] | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def tz(self) -> tzinfo:
        return self.config.timezone or UTC

    @property
    def horizon(self) -> float:
        return self.config.horizon_minutes

    def _habit_predictor(self) -> Predictor:
        """The habit replay of the scores: the ensemble at the current weights."""
        if self._habit is None:
            self._habit = EnsembleHabit(
                tz=self.tz,
                horizon_min=self.horizon,
                weights=self._ensemble.weights,
                trip_hours=self.config.trip_absence_hours,
                short_memory_half_life_days=self.config.short_memory_half_life_days,
            )
        return self._habit

    def _habit_of_store(self) -> Habit:
        """The habit model of the whole store (every closed absence but excluded ones)."""
        if self._habit_model is None or self._habit_model[0] != self._store_version:
            self._habit_model = (
                self._store_version,
                Habit(self._store.all(), self.tz, self.config.short_memory_half_life_days),
            )
        return self._habit_model[1]

    def _usable_before(self, when: datetime) -> list[Episode]:
        """Closed routine absences and trips that returned at or before ``when``."""
        return [e for e in self._store.all() if e.kind != "x" and e.returned_at <= when]

    def _changed(self) -> None:
        self.version += 1

    def _store_changed(self) -> None:
        self._store_version += 1
        self.version += 1

    def _scorable(self, ep: Episode) -> bool:
        return ep.kind == "e" and minutes_between(ep.left_at, ep.returned_at) > self.horizon

    @property
    def is_home(self) -> bool | None:
        return self._is_home

    @property
    def away_since(self) -> datetime | None:
        """Start of the current absence (UTC); a brief home blip does not restart it."""
        return self._away_since if self._is_home is False else None

    @property
    def unclosed_since(self) -> datetime | None:
        """Start of the absence not closed yet (UTC): away, or home but within
        ``MIN_HOME_STAY_MINUTES`` of the return (a quick departure would continue it)."""
        if self._is_home is False:
            return self._away_since
        return self._arrival[1] if self._arrival is not None else None

    def last_arrival(self) -> datetime | None:
        """The latest return home known (UTC): the one waiting for its stay to be
        confirmed, else the latest stored return; None without any."""
        if self._arrival is not None:
            return self._arrival[0]
        backs = [e.returned_at for e in self._store.all() if e.kind != "x"]
        return max(backs) if backs else None

    @property
    def store(self) -> EpisodeStore:
        """The permanent episode store (read only for callers)."""
        return self._store

    @property
    def gps(self) -> GpsCalibration:
        """The GPS calibration (LR counts, pending observations)."""
        return self._gps

    @property
    def weights(self) -> list[float]:
        """The ensemble weights, in ``experts.EXPERTS`` order."""
        return list(self._ensemble.weights)

    def records(self) -> list[ScoreRecord]:
        """Score records of the last ``window`` scorable absences, oldest first."""
        return [self._records[i] for i in sorted(self._records)]

    def open_buffer(self) -> bytes:
        """Served bytes of the absence in progress (``MISSING`` where not sampled)."""
        return bytes(self._open)

    def episode_counts(self) -> dict[str, int]:
        """Stored episodes by kind (``e`` routine, ``t`` trip, ``x`` excluded)."""
        counts = {"e": 0, "t": 0, "x": 0}
        for ep in self._store.all():
            counts[ep.kind] += 1
        return counts

    # ---------------------------------------------------------------- lifecycle
    def reset(self) -> None:
        """Forget everything learnt (episodes, scores, GPS calibration, presence)."""
        self._init_state()
        self.version += 1
        self.buffer_version += 1
        self._store_version += 1

    def observe_transition(
        self, transition: PresenceTransition, is_holiday: bool = False
    ) -> Episode | None:
        """Record a live presence change; returns the episode it closed, if any.

        An arrival closes the absence only once the stay lasted
        ``MIN_HOME_STAY_MINUTES`` (here at the next departure, or in :meth:`resolve`):
        a quick new departure continues the same absence (drive-by, zone-edge jitter).
        """
        ts = to_utc(transition.ts)
        if not transition.is_home:
            if self._is_home is False and self._away_since is not None:
                return None  # duplicate away report
            self._is_home = False
            arrival = self._arrival
            if arrival is not None and minutes_between(arrival[0], ts) < MIN_HOME_STAY_MINUTES:
                self._arrival = None  # brief home blip: the absence goes on
                _arrived, self._away_since, self._away_holiday = arrival
                # v0.4 closed the absence at the arrival (migrated as ``m``): it goes on.
                if self._store.remove_departure(self._away_since, keep_sources=("l",)):
                    self._records.pop(int(self._away_since.timestamp()), None)
                    self._records_version += 1
                    self._store_changed()
                else:
                    self._changed()
                return None
            closed = self._close_arrival()
            self._away_since, self._away_holiday = ts, is_holiday
            self._open, self._open_q = bytearray(), []
            self._changed()
            return closed

        was_away = self._is_home is False
        self._is_home = True
        left = self._away_since
        self._away_since = None
        if not was_away or left is None:
            if self._arrival is None:
                # no known departure: no absence to judge them by (nor to tell a trip)
                self._gps.pending = []
            self._changed()
            return None
        closed = self._close_arrival()
        self._arrival = (ts, left, self._away_holiday)
        self._changed()
        return closed

    def resolve(self, now: datetime, is_home: bool) -> Episode | None:
        """Periodic bookkeeping; returns the episode closed by a confirmed arrival."""
        now = to_utc(now)
        if is_home:
            closed = None
            if self._arrival is not None:
                if minutes_between(self._arrival[0], now) < MIN_HOME_STAY_MINUTES:
                    return None  # a quick new departure would continue the absence
                closed = self._close_arrival()
            self._gps.drop_stale(now)
            return closed
        # Pending GPS observations are settled when the absence closes, not here: an
        # absence that turns out to be a trip must not have taught the cells (A11).
        return None

    def _close_arrival(self) -> Episode | None:
        if self._arrival is None:
            return None
        arrived, left, holiday = self._arrival
        self._arrival = None
        if minutes_between(left, arrived) > self.config.trip_absence_hours * 60.0:
            self._gps.pending = []  # a trip: its observations are not routine (A11)
        else:
            self._gps.settle(arrival=arrived)
        episode = self._close(left, arrived, holiday)
        self._open, self._open_q = bytearray(), []
        self._changed()
        return episode

    def _close(self, left: datetime, returned: datetime, holiday: bool) -> Episode | None:
        """Append a closed absence to the store and score it (dropped if too short)."""
        minutes = minutes_between(left, returned)
        if minutes < self.config.min_absence_minutes:
            return None
        kind = "t" if minutes > self.config.trip_absence_hours * 60.0 else "e"
        episode = Episode(left, returned, kind, day_type(left, self.config.timezone, holiday), "l")
        history = self._usable_before(episode.left_at)
        if self._store.merge([episode]):
            self._store_changed()
        else:
            self._changed()
        self._drop_orphan_records()
        if self._scorable(episode):
            # scored with the weights in force during the absence, then learnt from
            record = score_episode(
                history, episode, self._habit_predictor(), None, self.horizon, tz=self.tz
            )
            hits, n = self._q25_counts(episode, record)
            record = replace(
                record, served=self._served_bytes(episode, record), q25_hits=hits, q25_n=n
            )
            self._records[record.index] = record
            self._trim_records()
            self._records_version += 1
        if kind == "e":
            self._learn(history, episode)
        return episode

    def _learn(self, history: Sequence[Episode], episode: Episode) -> None:
        """Fixed-share update of the ensemble weights from a closed routine absence."""
        habit = Habit(history, self.tz, self.config.short_memory_half_life_days)
        losses, n = expert_losses(habit, episode, self.horizon, STEP_MIN)
        if n:
            self._ensemble.update(losses, n)
            self._habit = None  # the replay predictor holds the old weights

    def _served_bytes(self, episode: Episode, record: ScoreRecord) -> bytes | None:
        """The open buffer aligned on the episode's landmarks; gaps take the habit replay."""
        full = len(landmarks(episode.left_at, episode.returned_at, STEP_MIN, max_n=1 << 30))
        start = full - record.n  # ``landmarks`` keeps the last MAX_LANDMARKS
        buf = bytes(self._open[start:full])
        buf += bytes([MISSING]) * (record.n - len(buf))
        if record.n == 0 or all(b == MISSING for b in buf):
            return None
        habit = record.habit or bytes(record.n)
        return bytes(b if b != MISSING else h for b, h in zip(buf, habit, strict=True))

    def _q25_counts(self, episode: Episode, record: ScoreRecord) -> tuple[int, int]:
        """(arrivals before the published q25, landmarks with one) of the record."""
        full = len(landmarks(episode.left_at, episode.returned_at, STEP_MIN, max_n=1 << 30))
        hits = n = 0
        for k in range(full - record.n, min(full, len(self._open_q))):
            q = self._open_q[k]
            if q < 0:
                continue
            n += 1
            at = episode.left_at + timedelta(minutes=STEP_MIN * (k + 1))
            hits += minutes_between(at, episode.returned_at) < q
        return hits, n

    def _trim_records(self) -> None:
        """Keep the records of the last ``window`` scorable routine episodes."""
        keep = self._window_indices()
        for index in [i for i in self._records if i not in keep]:
            del self._records[index]

    def _window_indices(self) -> set[int]:
        scorable = [e for e in self._store.routine() if self._scorable(e)]
        tail = scorable[-self.window :] if self.window > 0 else []
        return {int(e.left_at.timestamp()) for e in tail}

    def _drop_orphan_records(self) -> None:
        routine = {int(e.left_at.timestamp()) for e in self._store.routine()}
        for index in [i for i in self._records if i not in routine]:
            del self._records[index]
            self._records_version += 1
        if self._stash:
            excluded = {int(e.left_at.timestamp()) for e in self._store.all() if e.kind == "x"}
            self._stash = {i: r for i, r in self._stash.items() if i in excluded}

    def _record_fits(self, rec: ScoreRecord, episodes: dict[int, Episode]) -> bool:
        """``rec`` belongs to the stored absence of its index (same landmarks)."""
        ep = episodes.get(rec.index)
        return ep is not None and len(landmarks(ep.left_at, ep.returned_at, STEP_MIN)) == rec.n

    # ---------------------------------------------------------------- exclusions
    def exclude(self, start: datetime, end: datetime) -> int:
        """Exclude the closed absences departing in ``[start, end)`` (spec §4.5).

        They stay stored (kind ``x``) and are ignored everywhere: risk sets, the
        score window and the maturity (their records are set aside, and an older
        absence enters the window: ``needs_rescore``), the GPS warm-up. Learnt state
        is not unlearnt: the ensemble weights and the GPS cells keep what they took
        from them live. Returns how many were excluded.
        """
        n = self._store.exclude(start, end)
        if n:
            routine = {int(e.left_at.timestamp()) for e in self._store.routine()}
            for index in [i for i in self._records if i not in routine]:
                self._stash[index] = self._records.pop(index)
            self._records_version += 1
            self._store_changed()
        return n

    def include(self, start: datetime, end: datetime) -> int:
        """Undo ``exclude`` for the absences departing in ``[start, end)``.

        Their records come back as they were (served bytes included) and the window
        is trimmed again, so including what was excluded restores the previous
        scores and maturity exactly. Returns how many were included.
        """
        n = self._store.include(start, end)
        if n:
            routine = {int(e.left_at.timestamp()): e for e in self._store.routine()}
            for index in [i for i in self._stash if i in routine]:
                rec = self._stash.pop(index)
                if self._record_fits(rec, routine):
                    self._records[index] = rec
            self._trim_records()
            self._records_version += 1
            self._store_changed()
        return n

    # --------------------------------------------------------------- landmarks
    def observe_landmark(
        self, now: datetime, probability: float, q25_minutes: float | None = None
    ) -> bool:
        """Record the served probability (and q25 of the arrival) at the current landmark.

        Landmarks are ``away_since + k x 10 min`` (k >= 1). The first call at or after
        a landmark fills it; landmarks missed (restart, outage) stay ``MISSING`` and
        take the habit replay at close. ``q25_minutes``: the published first quartile
        of the arrival, minutes from ``now`` (``maturity.arrival_q25_coverage``).
        Returns True when a landmark was filled.
        """
        start = self.away_since
        if start is None:
            return False
        k = int(minutes_between(start, to_utc(now)) // STEP_MIN)
        limit = int(self.config.trip_absence_hours * 60.0 // STEP_MIN)
        if k < 1 or k > limit:
            return False
        if len(self._open) < k:
            self._open.extend([MISSING] * (k - len(self._open)))
        if self._open[k - 1] != MISSING:
            return False
        p = min(max(float(probability), 0.0), 1.0)
        self._open[k - 1] = round(p * SERVED_SCALE)
        if len(self._open_q) < k:
            self._open_q.extend([-1] * (k - len(self._open_q)))
        if q25_minutes is not None and q25_minutes >= 0:
            # minutes from the landmark (the call may come a little after it)
            late = minutes_between(start + timedelta(minutes=STEP_MIN * k), to_utc(now))
            self._open_q[k - 1] = round(float(q25_minutes) + late)
        self.buffer_version += 1
        return True

    # -------------------------------------------------------------- prediction
    def _departure_day_type(self, model_input: ModelInput, left_at: datetime) -> str:
        """Day type of the departure day (the habits are keyed on it); today's holiday
        flag only when the model did not see the departure."""
        if self._away_since is not None and abs(minutes_between(self._away_since, left_at)) < 1:
            holiday = self._away_holiday
        else:
            holiday = model_input.is_holiday
        return day_type(left_at, self.config.timezone, holiday)

    def predict(self, model_input: ModelInput) -> Prediction:
        """The served distribution and what is read from it (pure).

        Habits: the ensemble of the experts over the store. GPS: ``pi`` from the
        intercept of the evidence's cell on the habit log-odds (offset-logistic,
        ``gps_calibration.posterior``), with the kinematic ETA when
        approaching; the straight-line distance at the top speed bounds the arrival.
        ``probability`` is ``distribution.cdf(horizon)``; ``eta`` the median.
        """
        cfg = self.config
        now = to_utc(model_input.now)
        if model_input.is_home:
            return Prediction(
                probability=1.0,
                prior_probability=None,
                likelihood_ratio=1.0,
                eta=None,
                eta_habit=None,
                eta_position=None,
                approach_speed_kmh=None,
                approach_class=None,
                distance_m=None,
                is_home=True,
                reason={"at_home": True, "fusion": FUSION, "active_model": ACTIVE_MODEL},
            )
        left_at = to_utc(model_input.left_at) if model_input.left_at else self.away_since
        left_at = min(left_at, now) if left_at is not None else now
        s = Situation(left_at, now, self._departure_day_type(model_input, left_at))
        weights = self._ensemble.weights
        calibration = self.calibration()
        habit = calibration.apply(self._habit_of_store().distribution(s, weights))
        p_habit = habit.cdf(self.horizon)

        ev = compute_evidence(
            model_input.fixes, now, cfg.regression_window_minutes, cfg.max_fix_accuracy_m
        )
        pos_min = position_eta_minutes(ev.distance_m, ev.speed_kmh, self.horizon)
        # Physical bound, whatever the horizon: too far to be home before travel_min.
        # A stationary phone reports rarely, so fall back to the last known fix and its age.
        feas_distance, feas_age = ev.distance_m, 0.0
        if feas_distance is None and model_input.last_fix is not None:
            feas_distance = model_input.last_fix.distance_m
            feas_age = max(minutes_between(to_utc(model_input.last_fix.ts), now), 0.0)
        key = cell_of(ev.approach_class, feas_distance)
        lr = self._gps.likelihood_ratio(key)
        pi = None
        if key is not None:
            pi = min(max(posterior(p_habit, self._gps.cells[key]), P_MIN), P_MAX)
        travel_min = min_travel_minutes(feas_distance)
        travel_at_fix = travel_min  # the bound when the fix was taken (on_trip)
        if travel_min is not None:
            travel_min = max(travel_min - feas_age, 0.0)
        dist = apply_evidence(
            habit,
            horizon_minutes=self.horizon,
            pi=pi,
            eta_minutes=pos_min,
            min_minutes=travel_min,
        )
        probability = dist.cdf(self.horizon)
        minutes_away = minutes_between(left_at, now)
        # The bound is judged at the fix time, not aged: an old fix far away keeps the
        # trip on until a new fix brings home within ON_TRIP_FEASIBILITY_MINUTES.
        on_trip = minutes_away > cfg.trip_absence_hours * 60.0 or (
            travel_at_fix is not None and travel_at_fix > ON_TRIP_FEASIBILITY_MINUTES
        )

        def at(minutes: float | None) -> datetime | None:
            return now + timedelta(minutes=minutes) if minutes is not None else None

        local_left = to_local(left_at, cfg.timezone)
        leading = max(range(len(EXPERTS)), key=lambda k: weights[k])
        reason: dict[str, Any] = {
            "left_at_local": local_left.strftime("%H:%M"),
            "shift_label": shift_label(local_left.hour),
            "minutes_away": round(minutes_away, 1),
            "prior": round(p_habit, 4),
            "approach_class": ev.approach_class,
            "evidence": key,
            # spec §4.6: "none" without any fix (habits only), else the cell's motion
            "gps": key.split("_", 1)[0] if key is not None else GPS_NONE,
            "approach_speed_kmh": round(ev.speed_kmh, 1) if ev.speed_kmh is not None else None,
            "distance_km": round(ev.distance_m / 1000.0, 2) if ev.distance_m is not None else None,
            "lr": round(lr, 3),
            "eta_source": dist.source,
            "fusion": FUSION,
            "active_model": ACTIVE_MODEL,
            "leading_expert": EXPERTS[leading].name,
            "probability_bayes": round(pi, 4) if pi is not None else None,
            "feasible": travel_min is None or travel_min <= self.horizon,
            "min_travel_minutes": round(travel_min, 1) if travel_min is not None else None,
            "on_trip": on_trip,
        }
        if timing.ENABLED:  # only while the map is served
            reason["calibration_weight"] = round(calibration.weight, 3)
        return Prediction(
            probability=probability,
            prior_probability=p_habit,
            likelihood_ratio=lr,
            eta=at(dist.quantile(0.5)),
            eta_habit=at(habit.quantile(0.5)),
            eta_position=at(pos_min),
            approach_speed_kmh=ev.speed_kmh,
            approach_class=ev.approach_class,
            distance_m=ev.distance_m,
            is_home=False,
            evidence_key=key,
            reason=reason,
            distribution=dist,
        )

    def observe_gps(self, model_input: ModelInput, prediction: Prediction) -> bool:
        """Queue a GPS calibration observation (``GpsCalibration.observe``); True if queued."""
        if model_input.is_home or prediction.is_home:
            return False
        if prediction.evidence_key is None or prediction.prior_probability is None:
            return False
        if prediction.reason.get("feasible") is False:
            return False  # too far to be home within the horizon: nothing to learn (A11)
        left_at = to_utc(model_input.left_at) if model_input.left_at else self.away_since
        queued = self._gps.observe(
            now=model_input.now,
            left_at=left_at,
            key=prediction.evidence_key,
            # the offset in force now, not at the settlement
            z=habit_offset(prediction.prior_probability),
            horizon_minutes=self.horizon,
            trip_hours=self.config.trip_absence_hours,
        )
        if queued:
            self.buffer_version += 1
        return queued

    # ----------------------------------------------------------------- history
    def load_history(
        self,
        transitions: Iterable[PresenceTransition],
        fixes: Iterable[PositionFix] = (),
        holidays: Iterable[datetime | date] = (),
        replace: bool = False,
        rescore: bool = True,
    ) -> int:
        """Merge recorder history (source ``r``) into the store; returns rows changed.

        A live episode (``l``) at the same departure wins. ``replace=True`` rebuilds
        the store from the history alone. The GPS calibration is warmed from
        ``fixes`` when it has no observation yet (always with ``replace``). The score
        records of the window are rebuilt (served bytes kept): here, or with
        ``rescore=False`` by the caller (``rescore(full=changed > 0)``, or the same
        through ``rescore_job`` outside its locks).
        """
        built = build_episodes(transitions, self.config, holidays)
        tz = self.config.timezone
        rebuilt = [
            Episode(e.left_at, e.returned_at, kind, day_type(e.left_at, tz, e.is_holiday), "r")
            for kind, items in (("e", built.episodes), ("t", built.trips))
            for e in items
        ]
        if replace:
            self._store = EpisodeStore(rebuilt)
            self._records = {}
            changed = len(rebuilt)
            self._is_home, self._away_since = built.is_home, built.away_since
            self._away_holiday, self._arrival = False, None
            self._open, self._open_q = bytearray(), []
        else:
            changed = self._store.merge(rebuilt)
            if built.is_home is not None:
                if _epoch(built.away_since) != _epoch(self._away_since):
                    self._away_holiday = False
                    if built.away_since is not None:
                        self._open, self._open_q = bytearray(), []
                    self._gps.pending = []  # observed in another absence than the new one
                    self._away_since = built.away_since
                self._is_home = built.is_home
        if changed or replace:  # the same rows again (an upgrade's bootstrap) change nothing
            self._store_changed()
        else:
            self._changed()
        fix_list = sorted(fixes, key=lambda f: to_utc(f.ts))
        warm = replace or self._gps_warm_pending or not self._gps.has_observations()
        if fix_list and warm:
            # Sampled here (cheap); the habit offsets and the fit come with the replay
            # (``rescore``/``run_rescore``, outside the integration's locks). The warm
            # stays owed (``gps.warm``) until then.
            stored = [e for e in self._store.all() if e.kind == "e"]  # trips: as live
            day_types = {e.left_at: e.day_type for e in stored}
            samples = self._gps.warm_samples(
                fix_list,
                [(e.left_at, e.returned_at) for e in stored],
                horizon_minutes=self.horizon,
                regression_window_minutes=self.config.regression_window_minutes,
                max_fix_accuracy_m=self.config.max_fix_accuracy_m,
                trip_hours=self.config.trip_absence_hours,
            )
            self._gps_samples = tuple((x, day_types[x[1]]) for x in samples)
        elif self._gps_warm_pending:  # nothing in the recorder to learn from
            self._gps_warm_pending = False
            self._changed()
        self._drop_orphan_records()
        # A changed store changes the histories behind the records: replay them all
        # (at the current weights). An unchanged one keeps the records as scored.
        if rescore:
            self.rescore(full=changed > 0)
        return changed

    # ---------------------------------------------------------------- scoring
    def rescore(self, full: bool = False) -> int:
        """Rebuild the score records of the window by habit replay; returns how many.

        Records already held for the window are kept unless ``full`` (then rebuilt,
        keeping their served bytes). Only the last ``window`` scorable absences are
        scored: the replay of the whole store costs minutes at 5000 episodes. The replay
        uses the ensemble at the current weights; a live record keeps the habit bytes
        scored with the weights in force during its absence. Records replayed with
        another habit configuration (habit version, trip clock) are rebuilt. A store
        without learnt weights warms them up first (``run_rescore``).

        The same as ``rescore_job`` + ``run_rescore`` + ``apply_rescore`` in one call
        (the integration runs the replay outside its locks).
        """
        job = self.rescore_job(full)
        if job is None:
            return 0
        result = run_rescore(job)
        self.apply_rescore(job, result)
        return len(result.records)

    def rescore_job(self, full: bool = False) -> RescoreJob | None:
        """A snapshot for ``run_rescore``; None when the window is complete and current."""
        full = full or self._habit_stale
        targets = self._window_indices()
        # a record without the PIT of its arrival (an older store) is replayed
        kept = (
            frozenset()
            if full
            else frozenset(
                i for i, r in self._records.items() if i in targets and r.pit is not None
            )
        )
        if not self._needs_warmup and targets <= kept and self._gps_samples is None:
            if set(self._records) != targets:  # records left the window: drop them
                self._records = {i: r for i, r in self._records.items() if i in targets}
                self._records_version += 1
                self._changed()
            self._habit_stale = False
            return None
        # a full replay stays owed (needs_rescore) until one is applied
        self._habit_stale = full
        return RescoreJob(
            episodes=tuple(self._store.all()),
            weights=tuple(self._ensemble.weights),
            targets=frozenset(targets - kept) if not self._needs_warmup else frozenset(targets),
            kept=kept if not self._needs_warmup else frozenset(),
            served={i: r for i, r in self._records.items() if i in targets and r.served},
            warmup=WARMUP_ABSENCES if self._needs_warmup else 0,
            full=full or self._needs_warmup,
            store_version=self._store_version,
            tz=self.tz,
            horizon=self.horizon,
            trip_hours=self.config.trip_absence_hours,
            short_memory=self.config.short_memory_half_life_days,
            gps_samples=self._gps_samples,
            kept_pits=tuple(self._records[i].pit for i in sorted(kept) if i in self._records),
            pit_only=(
                {}
                if full or self._needs_warmup
                else {i: r for i, r in self._records.items() if i in targets and r.pit is None}
            ),
        )

    def apply_rescore(self, job: RescoreJob, result: RescoreResult) -> bool:
        """Take the replay of ``job``; False (nothing changed) if the store moved on."""
        if job.store_version != self._store_version or job.horizon != self.horizon:
            return False
        records = {i: self._records[i] for i in job.kept if i in self._records}
        records.update((r.index, r) for r in result.records)
        self._records = records
        self._records_version += 1
        if job.full:
            self._habit_stale = False
        if result.weights is not None:
            self._ensemble = Ensemble(result.weights)
            self._habit = None
            self._needs_warmup = False
        if result.gps is not None and job.gps_samples is self._gps_samples:
            self._gps.relearn(result.gps)
            self._gps_samples = None
            self._gps_warm_pending = False
            self.buffer_version += 1
        self._changed()
        return True

    def owe_full_rescore(self) -> None:
        """Mark the whole window for the next replay (``rescore_job``)."""
        self._habit_stale = True

    def needs_rescore(self) -> bool:
        """True when a record of the window is missing or stale (cheap check)."""
        return (
            self._habit_stale
            or self._needs_warmup
            or self._gps_samples is not None
            or not self._window_indices() <= set(self._records)
            or any(r.pit is None for r in self._records.values())
        )

    def maturity(self, threshold: float) -> MaturityReport:
        """Maturity from the score records at the return ``threshold`` (cached)."""
        key = (threshold, self._records_version, self._store_version, self.horizon)
        if self._maturity is None or self._maturity[0] != key:
            report = maturity(
                self.records(),
                self._store.all(),
                threshold,
                self.horizon,
                self.window,
                tz=self.tz,
                step_min=STEP_MIN,
                off_hysteresis=OFF_HYSTERESIS,
            )
            self._maturity = (key, report)
        return self._maturity[1]

    def calibration(self) -> Calibration:
        """The timing calibration learnt from the PITs of the window's records (cached;
        ``calibration.fit_calibration``): applied to the habit distribution in
        ``predict``, before the GPS evidence and the house aggregation."""
        if self._calibration is None or self._calibration[0] != self._records_version:
            self._calibration = (
                self._records_version,
                fit_calibration(r.pit for r in self.records()),
            )
        return self._calibration[1]

    def diagnostics(self) -> dict[str, Any]:
        """Diagnostics not exposed elsewhere: the reliability table of the score window
        (``maturity.reliability``), the day types of the stored absences (excluded ones
        apart) and of the absence in progress, the records set aside by exclusions."""
        counts = {"w": 0, "r": 0}
        for ep in self._store.all():
            if ep.kind != "x":
                counts[ep.day_type] += 1
        away = self.away_since
        return {
            "reliability": reliability(
                self.records(), self._store.all(), self.horizon, step_min=STEP_MIN
            ),
            "day_types": {
                "stored": counts,
                "departure": (
                    day_type(away, self.config.timezone, self._away_holiday)
                    if away is not None
                    else None
                ),
            },
            "set_aside_records": len(self._stash),
        }

    def calibration_state(self) -> dict[str, Any]:
        """Diagnostics: the map the window's PITs give, also while it is not served
        (``calibration.ENABLED`` off: ``enabled`` says so)."""
        return fit_calibration((r.pit for r in self.records()), enabled=True).as_dict()

    # ------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe blocks of the schema-v3 person (see the module docstring)."""
        if self._columns is None or self._columns[0] != self._store_version:
            self._columns = (self._store_version, self._store.to_columns())
        records = self.records()
        arrival = self._arrival
        open_t0 = self.away_since or (arrival[1] if arrival is not None else None)
        # An owed replay stays owed across a save: stale habit bytes keep a habit
        # version that no build has (rebuilt at the next load), and weights still to
        # be warmed up are not written (equal shares are not learnt weights).
        habit_key = {**self._habit_key(), "hv": 0} if self._habit_stale else self._habit_key()
        out = {
            "episodes": self._columns[1],
            "absence": {
                "is_home": self._is_home,
                "since": _epoch(self._away_since),
                "holiday": self._away_holiday,
                "arrival": (
                    [_epoch(arrival[0]), _epoch(arrival[1]), arrival[2]]
                    if arrival is not None
                    else None
                ),
            },
            "scores": {**habit_key, **_records_block(records)},
            "ensemble": self._ensemble.to_dict(),
            "gps": {
                **self._gps.to_dict(),
                "h": self.horizon,
                # a warm-up sampled but not applied yet stays owed across a restart
                "warm": self._gps_warm_pending or self._gps_samples is not None,
            },
            "open": (
                {"t0": _epoch(open_t0), "p": _b64(bytes(self._open)), "q": list(self._open_q)}
                if open_t0 is not None and self._open
                else None
            ),
        }
        if self._stash:  # 0.7.0 and older ignore it (and drop it on save)
            stash = [self._stash[i] for i in sorted(self._stash)]
            out["scores"]["x"] = _records_block(stash)
        if self._needs_warmup:
            del out["ensemble"]
        return out

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], config: ModelConfig, window: int = DEFAULT_WINDOW
    ) -> PersonModel:
        """Restore :meth:`to_dict` output (cheap: no replay; call :meth:`rescore`).

        Unreadable episode columns raise ValueError (the caller starts over); any
        other unreadable block falls back to its default.
        """
        model = cls(config, window)
        if not data:
            return model
        model._store = EpisodeStore.from_columns(data.get("episodes"))
        model._store_version = 1
        model._gps_warm_pending = True  # until a ``gps`` block says otherwise
        model._load_absence(data.get("absence"))
        model._load_gps(data.get("gps"))
        model._load_ensemble(data.get("ensemble"))
        model._load_scores(data.get("scores"))
        model._load_open(data.get("open"))
        return model

    def _load_absence(self, block: Any) -> None:
        if not isinstance(block, dict):
            return
        is_home = block.get("is_home")
        self._is_home = is_home if isinstance(is_home, bool) else None
        self._away_since = _from_epoch(block.get("since"))
        self._away_holiday = bool(block.get("holiday", False))
        arrival = block.get("arrival")
        if isinstance(arrival, list) and len(arrival) == 3:
            arrived, left = _from_epoch(arrival[0]), _from_epoch(arrival[1])
            if arrived is not None and left is not None and left <= arrived:
                self._arrival = (arrived, left, bool(arrival[2]))

    def _habit_key(self) -> dict[str, float]:
        """What the persisted habit bytes depend on (horizon, habit model, trip clock)."""
        return {
            "h": self.horizon,
            "hv": HABIT_VERSION,
            "th": self.config.trip_absence_hours,
            "sm": self.config.short_memory_half_life_days,
        }

    def _load_ensemble(self, block: Any) -> None:
        if block is None:  # a 0.5.0 store: learnt from the stored past at the rescore
            self._needs_warmup = bool(self._store.routine())
            return
        try:
            self._ensemble = Ensemble.from_dict(block, len(EXPERTS))
        except ValueError as err:
            _LOGGER.warning(
                "Unreadable ensemble weights (%s): learning them again from the stored absences",
                err,
            )
            self._needs_warmup = bool(self._store.routine())

    def _load_gps(self, block: Any) -> None:
        if not isinstance(block, dict):
            return  # no cells stored (v0.4 migration, D2): warm from the recorder
        if not cells_readable(block):
            # 0.6.0 LR counts (not convertible) or an unreadable block: default cells,
            # learnt again from the recorder (its pending rows are 0.6.0's, dropped).
            _LOGGER.info("No GPS cell calibration stored: learning it from the recorder")
            return
        if block.get("h") != self.horizon:
            # pending observations and segments wait for "a return within h"
            block = {"cells": block.get("cells"), "warm": block.get("warm")}
        self._gps = GpsCalibration.from_dict(block)  # validated: never raises
        self._gps_warm_pending = block.get("warm") is True

    @property
    def gps_warm_pending(self) -> bool:
        """The GPS cells have not been learnt from the recorder history yet."""
        return self._gps_warm_pending or self._gps_samples is not None

    def gps_warm_done(self) -> None:
        """The recorder had no history to warm the GPS cells from: stop waiting."""
        if self._gps_warm_pending:
            self._gps_warm_pending = False
            self._changed()

    def _load_scores(self, block: Any) -> None:
        if not isinstance(block, dict) or block.get("h") != self.horizon:
            return  # another horizon: served bytes describe another target, replay
        key = self._habit_key()
        # ``sm`` is missing before 0.9.0: those bytes were replayed at the default
        self._habit_stale = any(
            block.get(k, HABIT_KEY_DEFAULTS.get(k)) != v for k, v in key.items()
        )
        records = _records_of_block(block)
        if records is None:
            return
        routine = {int(e.left_at.timestamp()): e for e in self._store.routine()}
        self._records = {i: r for i, r in records.items() if self._record_fits(r, routine)}
        self._trim_records()
        stash = _records_of_block(block.get("x")) if isinstance(block.get("x"), dict) else None
        if stash:
            excluded = {int(e.left_at.timestamp()): e for e in self._store.all() if e.kind == "x"}
            self._stash = {i: r for i, r in stash.items() if self._record_fits(r, excluded)}

    def _load_open(self, block: Any) -> None:
        if not isinstance(block, dict):
            return
        t0 = _from_epoch(block.get("t0"))
        start = self.away_since or (self._arrival[1] if self._arrival is not None else None)
        if t0 is None or start is None or int(start.timestamp()) != int(t0.timestamp()):
            return  # buffer of another absence
        try:
            data = _unb64(block.get("p"))
        except ValueError:
            return
        limit = int(self.config.trip_absence_hours * 60.0 // STEP_MIN)
        if len(data) <= limit and all(b <= SERVED_SCALE or b == MISSING for b in data):
            self._open = bytearray(data)
            q = block.get("q")
            if _int_list(q, None) and len(q) <= len(data):
                self._open_q = list(q)


def _records_block(records: Sequence[ScoreRecord]) -> dict[str, list[Any]]:
    """The score columns of ``records`` (``scores`` block, and ``scores.x``)."""
    return {
        "i": [r.index for r in records],
        "n": [r.n for r in records],
        "hb": [r.habit_brier for r in records],
        "bb": [r.base_brier for r in records],
        "hp": [_b64(r.habit or b"") for r in records],
        "p": [_b64(r.served) if r.served is not None else None for r in records],
        "qh": [r.q25_hits for r in records],
        "qn": [r.q25_n for r in records],
        # 0.8.0 (timing calibration); older cores ignore it. Left out without any PIT,
        # so a block loaded from an older core saves back as it was.
        **(
            {"u": [_b64(r.pit) if r.pit is not None else None for r in records]}
            if any(r.pit is not None for r in records)
            else {}
        ),
    }


def _records_of_block(block: dict[str, Any]) -> dict[int, ScoreRecord] | None:
    """The records of score columns (``_records_block``); None when unreadable."""
    try:
        cols = [block[k] for k in ("i", "n", "hb", "bb", "hp", "p")]
        if len({len(c) for c in cols}) != 1:
            raise ValueError("score columns differ in length")
        records = {}
        for index, n, hb, bb, hp, p in zip(*cols, strict=True):
            habit, served = _unb64(hp), (_unb64(p) if p is not None else None)
            if not isinstance(index, int) or not isinstance(n, int) or len(habit) != n:
                raise ValueError("bad score record")
            if served is not None and len(served) != n:
                raise ValueError("bad served bytes")
            records[index] = ScoreRecord(index, n, float(hb), float(bb), served, habit)
    except (KeyError, TypeError, ValueError):
        return None
    qh, qn = block.get("qh"), block.get("qn")  # 0.6.0; a 0.5.0 block has none
    if _int_list(qh, len(records)) and _int_list(qn, len(records)):
        for (index, rec), hits, n in zip(list(records.items()), qh, qn, strict=True):
            if 0 <= hits <= n <= rec.n:
                records[index] = replace(rec, q25_hits=hits, q25_n=n)
    pits = _pits_of_column(block.get("u"), list(records.values()))
    if pits is not None:
        for (index, rec), pit in zip(list(records.items()), pits, strict=True):
            records[index] = replace(rec, pit=pit)
    return records


def _pits_of_column(value: Any, records: Sequence[ScoreRecord]) -> list[bytes | None] | None:
    """The ``u`` column (PIT bytes per record); None when missing or unreadable."""
    if not isinstance(value, list) or len(value) != len(records):
        return None
    out: list[bytes | None] = []
    try:
        for item, rec in zip(value, records, strict=True):
            pit = _unb64(item) if item is not None else None
            if pit is not None and (len(pit) != rec.n or any(b > SERVED_SCALE for b in pit)):
                return None
            out.append(pit)
    except ValueError:
        return None
    return out


def _int_list(value: Any, length: int | None) -> bool:
    """A JSON list of ints (not bools), of ``length`` items when given."""
    return (
        isinstance(value, list)
        and (length is None or len(value) == length)
        and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    )


__all__ = ["MISSING", "PersonModel"]

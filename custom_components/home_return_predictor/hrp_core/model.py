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
- the prediction engine: the v0.4 habit prior plus the GPS evidence fusion with the
  0.4.1 LR calibrator (``bayes_model.KernelBayesReturnModel``). Its episode lists are
  a view of the store (v0.4 retention: 10 half-lives on the habit clock).

Two change counters tell the caller what to persist: ``version`` moves on durable
changes (transitions, closed absences, merged history, rescoring, reset) and
``buffer_version`` on the open-absence buffer and pending GPS observations (flushed
by the caller's timer).

Persisted block (:meth:`to_dict`, merged into the schema-v3 person block)::

    "episodes": {...},                      # EpisodeStore columns
    "absence": {"is_home": false, "since": 1798000000, "holiday": false,
                "arrival": [arrived, left, holiday] | null},
    "scores": {"h": 90, "hl": 28, "th": 36, "i": [...], "n": [...], "hb": [...],
               "bb": [...], "hp": ["base64", ...], "p": ["base64" | null, ...]},
    "gps": {"lr": {...}, "pending": [...], "segments": {...}, "h": 90, "warm": false},
    "open": {"t0": 1798000000, "p": "base64"} | null

``scores`` holds the last ``window`` scorable records only (habit replay bytes ``hp``
and served bytes ``p``, same encoding); ``h`` is the horizon they were scored for,
``hl``/``th`` the half-life and trip clock of the habit replay. A different horizon at
load drops them (served bytes included) and the habit replay rebuilds them; a
different ``hl``/``th`` rebuilds only the habit side. ``gps.h`` is the horizon of the
pending observations and segments (dropped on a change; the LR counts are kept);
``gps.warm`` is true while the counts still wait for the recorder history (a person
migrated from v0.4 has no ``gps`` block at all: same meaning). Standard library only.
"""

from __future__ import annotations

import base64
import binascii
import logging
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, tzinfo
from typing import Any

from . import prior as _prior
from .alarms import DEFAULT_STEP_MIN
from .base import (
    AbsenceEpisode,
    ModelConfig,
    ModelInput,
    PositionFix,
    Prediction,
    PresenceTransition,
)
from .bayes_model import EPISODE_RETENTION_HALF_LIVES, KernelBayesReturnModel
from .daytype import day_type
from .episodes import (
    MIN_HOME_STAY_MINUTES,
    EpisodeStore,
    build_episodes,
    minutes_between,
    to_utc,
)
from .evaluation import HabitPrior, Predictor
from .maturity import DEFAULT_WINDOW, MaturityReport, maturity
from .prior import active_age_days, trip_spans
from .scoring import (
    SERVED_SCALE,
    ScoreRecord,
    landmarks,
    replay_scores,
    score_episode,
)
from .types import Episode

_LOGGER = logging.getLogger(__name__)

STEP_MIN = DEFAULT_STEP_MIN
MISSING = 255  # open buffer: landmark not sampled (restart, outage); > SERVED_SCALE
# The "returning" off-hysteresis of the integration: keep equal to
# const.RETURNING_OFF_HYSTERESIS (hrp_core cannot import the integration's const).
OFF_HYSTERESIS = 0.05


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
        self._engine = KernelBayesReturnModel(self.config)
        self._store = EpisodeStore()
        self._is_home: bool | None = None
        self._away_since: datetime | None = None
        self._away_holiday = False
        # Arrival waiting MIN_HOME_STAY_MINUTES (a quick new departure continues the
        # absence): (arrived_at, left_at, departure holiday flag).
        self._arrival: tuple[datetime, datetime, bool] | None = None
        self._open = bytearray()  # served bytes of the absence in progress
        self._records: dict[int, ScoreRecord] = {}  # last `window` scorable, by index
        self._habit: Predictor | None = None
        # A stored person without a ``gps`` block (migrated from v0.4, D2): its counts
        # must be learnt from the recorder history even if live observations come
        # first. (A model with no observation at all is warmed anyway.)
        self._gps_warm_pending = False
        # Stored habit bytes were replayed with another habit configuration.
        self._habit_stale = False
        self._view_version = -1
        self._records_version = 0
        self._columns: tuple[int, dict[str, Any]] | None = None
        self._maturity: tuple[tuple[Any, ...], MaturityReport] | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def tz(self) -> tzinfo:
        return self.config.timezone or UTC

    @property
    def horizon(self) -> float:
        return self.config.horizon_minutes

    def _habit_predictor(self) -> Predictor:
        if self._habit is None:
            self._habit = HabitPrior(
                _prior,
                tz=self.config.timezone,
                horizon_min=self.horizon,
                half_life_days=self.config.half_life_days,
                trip_hours=self.config.trip_absence_hours,
            )
        return self._habit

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
    def store(self) -> EpisodeStore:
        """The permanent episode store (read only for callers)."""
        return self._store

    @property
    def engine(self) -> KernelBayesReturnModel:
        """The v0.4 prediction engine (GPS calibration state lives there)."""
        return self._engine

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
            self._open = bytearray()
            self._changed()
            return closed

        was_away = self._is_home is False
        self._is_home = True
        left = self._away_since
        self._away_since = None
        if not was_away or left is None:
            if self._arrival is None:
                self._engine.settle_gps(arrival=ts)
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
            self._engine.drop_stale_gps(now)
            return closed
        if self._engine.settle_gps(now=now):
            self.buffer_version += 1
        return None

    def _close_arrival(self) -> Episode | None:
        if self._arrival is None:
            return None
        arrived, left, holiday = self._arrival
        self._arrival = None
        self._engine.settle_gps(arrival=arrived)
        episode = self._close(left, arrived, holiday)
        self._open = bytearray()
        self._changed()
        return episode

    def _close(self, left: datetime, returned: datetime, holiday: bool) -> Episode | None:
        """Append a closed absence to the store and score it (dropped if too short)."""
        minutes = minutes_between(left, returned)
        if minutes < self.config.min_absence_minutes:
            return None
        kind = "t" if minutes > self.config.trip_absence_hours * 60.0 else "e"
        episode = Episode(left, returned, kind, day_type(left, self.config.timezone, holiday), "l")
        self._store.merge([episode])
        self._store_changed()
        self._drop_orphan_records()
        if self._scorable(episode):
            history = [e for e in self._store.routine() if e.returned_at <= episode.left_at]
            record = score_episode(
                history, episode, self._habit_predictor(), None, self.horizon, tz=self.tz
            )
            record = replace(record, served=self._served_bytes(episode, record))
            self._records[record.index] = record
            self._trim_records()
            self._records_version += 1
        return episode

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

    # --------------------------------------------------------------- landmarks
    def observe_landmark(self, now: datetime, probability: float) -> bool:
        """Record the served probability at the current landmark of the absence.

        Landmarks are ``away_since + k x 10 min`` (k >= 1). The first call at or after
        a landmark fills it; landmarks missed (restart, outage) stay ``MISSING`` and
        take the habit replay at close. Returns True when a landmark was filled.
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
        self.buffer_version += 1
        return True

    # -------------------------------------------------------------- prediction
    def _sync_engine(self) -> None:
        if self._view_version != self._store_version:
            episodes, trips = self._engine_lists()
            self._engine.set_history(episodes, trips)
            self._view_version = self._store_version
        self._engine.set_presence(self._is_home, self.away_since, self._away_holiday)

    def _engine_lists(self) -> tuple[list[AbsenceEpisode], list[AbsenceEpisode]]:
        """v0.4 episode/trip lists: the store minus excluded episodes and episodes
        older than 10 half-lives on the habit clock (v0.4 retention, measured from the
        newest return so the view does not depend on "now")."""
        tz = self.config.timezone
        stored = [e for e in self._store.all() if e.kind != "x"]

        def absence(e: Episode) -> AbsenceEpisode:
            weekday = e.left_at.astimezone(tz or UTC).weekday()
            return AbsenceEpisode(
                e.left_at, e.returned_at, weekday, e.day_type == "r" and weekday < 5
            )

        episodes = [absence(e) for e in stored if e.kind == "e"]
        trips = [absence(e) for e in stored if e.kind == "t"]
        if not stored:
            return episodes, trips
        limit = EPISODE_RETENTION_HALF_LIVES * self.config.half_life_days
        spans = trip_spans(trips)
        now_ts = max(e.returned_at for e in stored).timestamp()

        def fresh(e: AbsenceEpisode) -> bool:
            return active_age_days(e.left_at.timestamp(), now_ts, spans) <= limit

        return [e for e in episodes if fresh(e)], [e for e in trips if fresh(e)]

    def predict(self, model_input: ModelInput) -> Prediction:
        """The v0.4 prediction: habit prior x calibrated GPS evidence (pure)."""
        self._sync_engine()
        return self._engine.predict(model_input)

    def arrival(self, model_input: ModelInput, prediction: Prediction) -> Any:
        """Arrival distribution while away (``arrival.ArrivalDistribution``) or None."""
        self._sync_engine()
        return self._engine.arrival(model_input, prediction)

    def observe_gps(self, model_input: ModelInput, prediction: Prediction) -> bool:
        """Queue a GPS calibration observation (see the engine); True if queued."""
        self._sync_engine()
        if self._engine.observe_gps(model_input, prediction):
            self.buffer_version += 1
            return True
        return False

    # ----------------------------------------------------------------- history
    def load_history(
        self,
        transitions: Iterable[PresenceTransition],
        fixes: Iterable[PositionFix] = (),
        holidays: Iterable[datetime | date] = (),
        replace: bool = False,
    ) -> int:
        """Merge recorder history (source ``r``) into the store; returns rows changed.

        A live episode (``l``) at the same departure wins. ``replace=True`` rebuilds
        the store from the history alone. The GPS calibration is warmed from
        ``fixes`` when it has no observation yet (always with ``replace``). The score
        records of the window are rebuilt (served bytes kept).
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
            self._away_holiday, self._arrival, self._open = False, None, bytearray()
        else:
            changed = self._store.merge(rebuilt)
            if built.is_home is not None:
                if _epoch(built.away_since) != _epoch(self._away_since):
                    self._away_holiday = False
                    if built.away_since is not None:
                        self._open = bytearray()
                    self._away_since = built.away_since
                self._is_home = built.is_home
        self._store_changed()
        fix_list = sorted(fixes, key=lambda f: to_utc(f.ts))
        warm = replace or self._gps_warm_pending or not self._engine.calibrator.has_observations()
        if fix_list and warm:
            self._sync_engine()
            self._engine.warm_gps(fix_list)
            self.buffer_version += 1
        if self._gps_warm_pending:  # learnt (or nothing in the recorder to learn from)
            self._gps_warm_pending = False
            self._changed()
        self._drop_orphan_records()
        self.rescore(full=True)
        return changed

    # ---------------------------------------------------------------- scoring
    def rescore(self, full: bool = False) -> int:
        """Rebuild the score records of the window by habit replay; returns how many.

        Records already held for the window are kept unless ``full`` (then rebuilt,
        keeping their served bytes). Only the last ``window`` scorable absences are
        scored: the replay of the whole store costs minutes at 5000 episodes. Records
        replayed with another habit configuration (half-life, trip clock) are rebuilt.
        """
        full = full or self._habit_stale
        self._habit_stale = False
        targets = self._window_indices()
        kept: dict[int, ScoreRecord] = {}
        served: dict[int, bytes] = {}
        for index, rec in self._records.items():
            if index not in targets:
                continue
            if rec.served is not None:
                served[index] = rec.served
            if not full:
                kept[index] = rec
        missing = targets - set(kept)
        fresh: list[ScoreRecord] = []
        if missing:
            fresh = replay_scores(
                self._store, self._habit_predictor(), self.horizon, tz=self.tz, only=missing
            )
        for rec in fresh:
            data = served.get(rec.index)
            if data is not None and len(data) == rec.n:
                rec = replace(rec, served=data)
            kept[rec.index] = rec
        if fresh or set(kept) != set(self._records):
            self._records = kept
            self._records_version += 1
            self._changed()
        return len(fresh)

    def needs_rescore(self) -> bool:
        """True when a record of the window is missing or stale (cheap check)."""
        return self._habit_stale or not self._window_indices() <= set(self._records)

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

    # ------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe blocks of the schema-v3 person (see the module docstring)."""
        if self._columns is None or self._columns[0] != self._store_version:
            self._columns = (self._store_version, self._store.to_columns())
        records = self.records()
        arrival = self._arrival
        open_t0 = self.away_since or (arrival[1] if arrival is not None else None)
        return {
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
            "scores": {
                **self._habit_key(),
                "i": [r.index for r in records],
                "n": [r.n for r in records],
                "hb": [r.habit_brier for r in records],
                "bb": [r.base_brier for r in records],
                "hp": [_b64(r.habit or b"") for r in records],
                "p": [_b64(r.served) if r.served is not None else None for r in records],
            },
            "gps": {
                **self._engine.gps_to_dict(),
                "h": self.horizon,
                "warm": self._gps_warm_pending,
            },
            "open": (
                {"t0": _epoch(open_t0), "p": _b64(bytes(self._open))}
                if open_t0 is not None and self._open
                else None
            ),
        }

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
        """What the persisted habit bytes depend on (horizon, half-life, trip clock)."""
        return {
            "h": self.horizon,
            "hl": self.config.half_life_days,
            "th": self.config.trip_absence_hours,
        }

    def _load_gps(self, block: Any) -> None:
        if not isinstance(block, dict):
            return  # no counts stored (v0.4 migration, D2): warm from the recorder
        if block.get("h") != self.horizon:
            # pending observations and segments wait for "a return within h"
            block = {"lr": block.get("lr"), "warm": block.get("warm")}
        try:
            self._engine.gps_from_dict(block)
        except (TypeError, ValueError, AttributeError) as err:
            # Counts only: worth less than the episodes. Start from the defaults and
            # learn them again from the recorder.
            _LOGGER.warning("Unreadable GPS calibration (%s): re-learning it", err)
            self._engine.gps_from_dict({})
            self._gps_warm_pending = True
            return
        self._gps_warm_pending = block.get("warm") is True

    @property
    def gps_warm_pending(self) -> bool:
        """The GPS counts have not been learnt from the recorder history yet."""
        return self._gps_warm_pending

    def gps_warm_done(self) -> None:
        """The recorder had no history to warm the GPS counts from: stop waiting."""
        if self._gps_warm_pending:
            self._gps_warm_pending = False
            self._changed()

    def _load_scores(self, block: Any) -> None:
        if not isinstance(block, dict) or block.get("h") != self.horizon:
            return  # another horizon: served bytes describe another target, replay
        key = self._habit_key()
        self._habit_stale = any(block.get(k) != v for k, v in key.items())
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
            return
        routine = {int(e.left_at.timestamp()): e for e in self._store.routine()}

        def matches(rec: ScoreRecord) -> bool:
            ep = routine.get(rec.index)
            return ep is not None and len(landmarks(ep.left_at, ep.returned_at, STEP_MIN)) == rec.n

        self._records = {i: r for i, r in records.items() if matches(r)}
        self._trim_records()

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


def served_probabilities(data: Sequence[int]) -> list[float | None]:
    """Decode an open buffer (``None`` where not sampled); for diagnostics and tests."""
    return [None if b == MISSING else b / SERVED_SCALE for b in data]


__all__ = ["MISSING", "PersonModel", "served_probabilities"]

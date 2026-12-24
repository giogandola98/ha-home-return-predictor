"""Data update coordinator: per-person models, listeners, mode logic, aggregation.

Concurrency rules:

* every model call runs in the executor while holding the person's
  ``PersonRuntime.lock`` (the model is never used concurrently);
* lock order is always ``HRPCoordinator._lock`` (updates/observations/retrain)
  then ``PersonRuntime.lock``; nothing holds a person lock for long work.

Persistence: each person is a ``PersonModel`` (permanent episode store, scores,
maturity); its JSON blocks are snapshotted in the executor whenever the model moved.
The store is written only on durable changes (presence transitions, a closed
absence, retrain, mode/option changes) and every ``BUFFER_FLUSH_MINUTES`` for the
open-absence buffer (landmark probabilities, pending GPS observations): at most
about 60 writes on a day away.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import partial
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STOP, STATE_OFF, STATE_ON
from homeassistant.core import (
    CALLBACK_TYPE,
    Event,
    EventStateChangedData,
    HomeAssistant,
    State,
    callback,
)
from homeassistant.helpers.event import (
    async_track_state_change_event,
    async_track_time_interval,
)
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from .const import (
    CONF_ARRIVAL_QUANTILE,
    CONF_DAY_TYPE_CALENDARS,
    CONF_DAY_TYPE_INVERT,
    CONF_DAY_TYPE_SENSORS,
    CONF_GPS,
    CONF_HOLIDAY_CALENDAR,
    CONF_HOME_ZONE,
    CONF_HORIZON_MINUTES,
    CONF_MATURITY_THRESHOLD,
    CONF_PERSON,
    CONF_RETURN_THRESHOLD,
    CONF_SHORT_MEMORY_HALF_LIFE,
    CONF_TRIP_HOURS,
    CONF_UPDATE_INTERVAL_MINUTES,
    DEFAULT_ACTIVE_MODEL,
    DEFAULT_ARRIVAL_QUANTILE,
    DEFAULT_HOME_ZONE,
    DEFAULT_HORIZON_MINUTES,
    DEFAULT_MATURITY_THRESHOLD,
    DEFAULT_RETURN_THRESHOLD,
    DEFAULT_SHORT_MEMORY_HALF_LIFE,
    DEFAULT_TRIP_HOURS,
    DEFAULT_UPDATE_INTERVAL_MINUTES,
    DOMAIN,
    EVENT_REARM_MINUTES,
    EVENT_RETURN_DETECTED,
    FIX_WINDOW_MINUTES,
    GPS_OFF,
    HISTORY_DAYS,
    HOUSE_ETA_MIN_PROBABILITY,
    LEGACY_EVENT_RETURN_DETECTED,
    MATURITY_HYSTERESIS,
    MODE_AUTO,
    MODE_LEARNING,
    MODE_LIVE,
    MODES,
    RETURNING_OFF_HYSTERESIS,
    SUBENTRY_PERSON,
)
from .history import (
    HistoryLoadError,
    HomeZone,
    async_load_person_history,
    async_load_rest_days,
    state_is_home,
    state_to_fix,
)
from .hrp_core import create_model
from .hrp_core.base import (
    ModelConfig,
    ModelInput,
    PositionFix,
    Prediction,
    PresenceTransition,
)
from .hrp_core.daytype import is_rest_day
from .hrp_core.house import (
    CoArrival,
    CoArrivalLearner,
    Row,
    co_arrival_from_episodes,
    colocated_pairs,
    episodes_of_columns,
    house_distribution,
    settled_until,
)
from .hrp_core.maturity import MaturityReport
from .hrp_core.migrate import from_epoch, person_block, to_epoch
from .hrp_core.model import GPS_NONE, PersonModel, run_rescore
from .hrp_core.survival import ArrivalDistribution
from .repairs import InputDiagnostics, async_raise_unreadable_person
from .storage import (
    QUARANTINE_KEY,
    QUARANTINE_MAX_BLOCKS,
    STORAGE_SCHEMA,
    HRPStorage,
    StoredData,
)

_LOGGER = logging.getLogger(__name__)

type HRPConfigEntry = ConfigEntry[HRPCoordinator]

REASON_STATE_UNKNOWN = "state unknown"
# {"co": CoArrival.to_dict(), "u": horizon, "x": {person: [joint, total]} shift of the
# exclusions (0.8.0, only when not zero)}: absent while the warm-up is owed
HOUSE_KEY = "house"
# The person of the candidate an announced return in force publishes (no person)
ANNOUNCED_CANDIDATE = None
OBSERVE_FLUSH_TIMEOUT = 10.0  # seconds to wait for pending observations on unload
BUFFER_FLUSH_MINUTES = 30  # the open-absence buffer is persisted at most this often


@dataclass(frozen=True)
class PersonConfig:
    """The settings of one person (their ``person`` subentry, spec §4.10)."""

    entity_id: str
    gps: bool = True  # GPS use auto; False: the person's fixes are never used
    calendars: tuple[str, ...] = ()  # personal day-type sources, OR-ed with the house's
    sensors: tuple[str, ...] = ()
    inverted: bool = False
    trip_hours: float | None = None  # trip threshold override (None: the house's)

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> PersonConfig:
        trip = data.get(CONF_TRIP_HOURS)
        return cls(
            entity_id=str(data[CONF_PERSON]),
            gps=data.get(CONF_GPS) != GPS_OFF,
            calendars=tuple(data.get(CONF_DAY_TYPE_CALENDARS) or ()),
            sensors=tuple(data.get(CONF_DAY_TYPE_SENSORS) or ()),
            inverted=bool(data.get(CONF_DAY_TYPE_INVERT, False)),
            trip_hours=float(trip) if trip else None,
        )


def person_configs(entry: ConfigEntry) -> dict[str, PersonConfig]:
    """The persons of an entry, in subentry order (one subentry per person)."""
    out: dict[str, PersonConfig] = {}
    for subentry in entry.subentries.values():
        if subentry.subentry_type == SUBENTRY_PERSON and CONF_PERSON in subentry.data:
            config = PersonConfig.from_data(subentry.data)
            out.setdefault(config.entity_id, config)
    return out


@dataclass
class PersonRuntime:
    """Mutable runtime state for one person."""

    entity_id: str
    slug: str
    model: PersonModel
    # One window replay at a time per person (the setup replay, a retrain)
    rescoring: asyncio.Lock = field(default_factory=asyncio.Lock)
    mode: str = MODE_AUTO
    effective_mode: str | None = None
    is_home: bool | None = None
    left_at: datetime | None = None
    event_left_at: datetime | None = None  # absence for which the return event fired
    fixes: deque[PositionFix] = field(default_factory=deque)
    last_fix: PositionFix | None = None  # survives pruning; cleared when home
    trackers: tuple[str, ...] = ()
    returning: bool = False
    snapshot: dict[str, Any] | None = None  # last PersonModel.to_dict() (executor)
    snapshot_version: int = -1  # model.version of the snapshot
    snapshot_buffer: int = -1  # model.buffer_version of the snapshot
    snapshot_at: float | None = None  # when it was taken (epoch)
    bootstrapped: bool = False  # recorder history merged at least once (persisted)
    last_error: str | None = None  # last per-person update error (logged once)
    below_since: datetime | None = None  # not returning since (re-arms the event)
    # Serialises every access to ``model`` (always in the executor) so the model
    # is never used concurrently. Only held for short jobs.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def add_fix(self, fix: PositionFix) -> bool:
        """Append a fix, skipping duplicates (person mirrors its source tracker)."""
        for old in reversed(self.fixes):
            if (
                abs((old.ts - fix.ts).total_seconds()) < 5
                and abs(old.distance_m - fix.distance_m) < 1
            ):
                return False
        self.fixes.append(fix)
        if self.last_fix is None or fix.ts >= self.last_fix.ts:
            self.last_fix = fix
        if len(self.fixes) > 1 and self.fixes[-2].ts > fix.ts:
            self.fixes = deque(sorted(self.fixes, key=lambda f: f.ts))
        return True

    def prune_fixes(self, now: datetime) -> None:
        """Drop fixes older than the tracking window, except the newest one before it:
        the first fix after a long silence is compared with it (departure evidence)."""
        cutoff = now - timedelta(minutes=FIX_WINDOW_MINUTES)
        while len(self.fixes) > 1 and self.fixes[1].ts < cutoff:
            self.fixes.popleft()


@dataclass
class PersonResult:
    """Result of one update for one person (read by entities)."""

    entity_id: str
    slug: str
    name: str
    is_home: bool | None
    prediction: Prediction | None  # None while the presence state is unknown
    maturity: MaturityReport
    mode: str  # selected mode (auto/learning/live)
    effective_mode: str  # learning/live
    returning: bool
    reason: str
    arrival: ArrivalDistribution | None = None  # while away: the served distribution
    left_at: datetime | None = None  # start of the current absence
    arrival_now: datetime | None = None  # ``arrival`` counts minutes from this update

    @property
    def state_unknown(self) -> bool:
        """True when the person's presence is unknown (no prediction)."""
        return self.is_home is None

    @property
    def advisory(self) -> bool:
        """True when the prediction should only be informative."""
        return self.effective_mode == MODE_LEARNING

    @property
    def active_model(self) -> str:
        """Model whose probability is served (``ensemble`` since 0.6.0)."""
        reason = self.prediction.reason if self.prediction is not None else {}
        return str(
            reason.get("active_model")
            or getattr(self.maturity, "active_model", None)
            or DEFAULT_ACTIVE_MODEL
        )


@dataclass
class HouseResult:
    """Aggregate over all persons with a known presence.

    Every house number is read from one distribution, the first arrival of the
    persons away (``house.house_distribution``, spec §4.8): ``away_probability`` is
    its ``F(horizon)``, ``next_eta`` its median, ``arrival`` the distribution itself
    while the house is empty (A16 for the house).
    """

    probability: float | None  # None when no person has a known presence
    occupied: bool
    persons_home: list[str]
    returning_persons: list[str]
    # Median of the house distribution, when its F(horizon) >= HOUSE_ETA_MIN_PROBABILITY
    next_eta: datetime | None
    mode: str
    away_probability: float = 0.0  # F(horizon) of the house distribution of those away
    # The person away most likely home by ``next_eta`` (the likely first arrival)
    eta_person: str | None = None
    persons_unknown: list[str] = field(default_factory=list)
    # (person, probability 0..1, ETA) of away persons with p >= HOUSE_ETA_MIN_PROBABILITY,
    # sorted by ETA (None last): each return judged on its own (blueprint).
    # The person is None for the one candidate of an announced return in force.
    candidates: list[tuple[str | None, float, datetime | None]] = field(default_factory=list)
    # The house distribution while the house is empty (None when someone is home);
    # minutes count from ``arrival_now``.
    arrival: ArrivalDistribution | None = None
    arrival_now: datetime | None = None
    arrival_quantile: float = DEFAULT_ARRIVAL_QUANTILE
    arrival_persons: dict[str, ArrivalDistribution] = field(default_factory=dict)
    empty_since: datetime | None = None  # the last person left at (house empty)
    rho: float = 0.0  # co-arrival share used by the house distribution
    together: list[list[str]] = field(default_factory=list)  # co-located persons now
    # The announced return in force (house empty, announced in the future): the house
    # distribution is then the step at it (``house_distribution(announced_minutes=)``).
    announced: datetime | None = None

    @property
    def advisory(self) -> bool:
        """True unless the aggregate relies on a live model."""
        return self.mode != MODE_LIVE

    @property
    def someone_returning(self) -> bool:
        """True when at least one person is returning."""
        return bool(self.returning_persons)


@dataclass
class HRPData:
    """Coordinator data."""

    persons: dict[str, PersonResult]
    house: HouseResult


@dataclass
class _Computed:
    """Executor result of one person update."""

    prediction: Prediction | None
    maturity: MaturityReport
    durable: bool  # episodes/presence/scores changed: persist soon
    buffered: bool  # only the open-absence buffer changed: persist on the timer
    arrival: ArrivalDistribution | None = None
    # the closed absences ending after the co-arrival horizon, and the start of the
    # absence not closed yet (epochs; None rows while the warm-up is owed)
    co_rows: list[Row] | None = None
    unclosed: float | None = None


def _fmt_dt(value: datetime | None) -> str | None:
    return dt_util.as_local(value).strftime("%H:%M") if value else None


def build_reason(prediction: Prediction, left_at: datetime | None) -> str:
    """Render a short human readable explanation of a prediction."""
    if prediction.is_home:
        return "at home"
    parts: list[str] = []
    if left_at is not None:
        label = prediction.reason.get("shift_label")
        parts.append(f"left {_fmt_dt(left_at)}" + (f" ({label})" if label else ""))
    if prediction.distance_m is not None:
        motion = ""
        speed = prediction.approach_speed_kmh
        if speed is not None:
            if speed > 1:
                motion = f"approaching {speed:.0f} km/h, "
            elif speed < -1:
                motion = f"moving away {-speed:.0f} km/h, "
            else:
                motion = "still, "
        parts.append(f"{motion}{prediction.distance_m / 1000:.1f} km")
    evidence = []
    if prediction.prior_probability is not None:
        evidence.append(f"habit P {prediction.prior_probability:.2f}")
    if prediction.evidence_key is not None:
        evidence.append(f"GPS LR {prediction.likelihood_ratio:.1f}")
    evidence.append(f"P {prediction.probability:.2f}")
    parts.append(", ".join(evidence))
    if prediction.reason.get("gps") == GPS_NONE:
        parts.append("gps: none")  # habits only (spec §4.6)
    if prediction.eta is not None:
        parts.append(f"ETA {_fmt_dt(prediction.eta)}")
    if active := prediction.reason.get("active_model"):
        parts.append(f"model {active}")
    return "; ".join(parts)[:255]


def _kept_while_announced(result: PersonResult) -> bool:
    """Whether a person's candidate stays beside an announced return in force: live,
    and not on a trip predicted from habits only (Phase 5 review M1)."""
    if result.effective_mode != MODE_LIVE:
        return False
    on_trip = result.prediction is not None and result.prediction.reason.get("on_trip")
    return not on_trip or (result.arrival is not None and result.arrival.source != "habit")


class HRPCoordinator(DataUpdateCoordinator[HRPData]):
    """Coordinate all persons of one config entry (one home zone)."""

    config_entry: HRPConfigEntry

    def __init__(self, hass: HomeAssistant, entry: HRPConfigEntry) -> None:
        """Initialize the coordinator."""
        options = entry.options
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=DOMAIN,
            update_interval=timedelta(
                minutes=options.get(CONF_UPDATE_INTERVAL_MINUTES, DEFAULT_UPDATE_INTERVAL_MINUTES)
            ),
        )
        # What the entry looked like when built: a later change of these reloads it,
        # a change of the person subentries only is applied live (``__init__``).
        self.built_from = (dict(entry.data), dict(options))
        self.person_configs: dict[str, PersonConfig] = person_configs(entry)
        self.person_ids: list[str] = list(self.person_configs)
        self.home_zone_id: str = entry.data.get(CONF_HOME_ZONE, DEFAULT_HOME_ZONE)
        self.return_threshold: float = options.get(CONF_RETURN_THRESHOLD, DEFAULT_RETURN_THRESHOLD)
        self.arrival_quantile: float = float(
            options.get(CONF_ARRIVAL_QUANTILE, DEFAULT_ARRIVAL_QUANTILE)
        )
        self.maturity_threshold: float = options.get(
            CONF_MATURITY_THRESHOLD, DEFAULT_MATURITY_THRESHOLD
        )
        # Day-type sources (spec §4.5); a 0.7.0 holiday calendar is one of the calendars.
        calendars = options.get(CONF_DAY_TYPE_CALENDARS)
        if calendars is None:
            calendars = (
                [options[CONF_HOLIDAY_CALENDAR]] if options.get(CONF_HOLIDAY_CALENDAR) else []
            )
        self.day_type_calendars: list[str] = list(calendars)
        self.day_type_sensors: list[str] = list(options.get(CONF_DAY_TYPE_SENSORS) or [])
        self.day_type_inverted: bool = bool(options.get(CONF_DAY_TYPE_INVERT, False))
        # datetime.house_expected_return (restored by the entity); None when not set
        self.announced_return: datetime | None = None
        self.announced_set_at: datetime | None = None  # when it was set (restored too)
        # the first update that saw it with the house empty (restored too): from then
        # an arrival clears it, so only an arrival after it makes a restored value stale
        self.announced_armed_at: datetime | None = None
        # The house's model settings; a person's trip threshold may override them
        # (``config_of``). The retired ``half_life_days`` option is ignored (D6).
        self.model_config = ModelConfig(
            horizon_minutes=float(options.get(CONF_HORIZON_MINUTES, DEFAULT_HORIZON_MINUTES)),
            timezone=dt_util.get_default_time_zone(),
            trip_absence_hours=float(options.get(CONF_TRIP_HOURS, DEFAULT_TRIP_HOURS)),
            short_memory_half_life_days=float(
                options.get(CONF_SHORT_MEMORY_HALF_LIFE, DEFAULT_SHORT_MEMORY_HALF_LIFE)
            ),
        )
        self.storage = HRPStorage(hass, entry.entry_id)
        self.persons: dict[str, PersonRuntime] = {}
        self.last_predictions: dict[str, Prediction] = {}
        self._lock = asyncio.Lock()
        self._to_rescore: list[str] = []  # stored models to replay after the setup
        # The background replays (setup rescore, bootstrap retrain): async_wait_rescore
        self._background: list[asyncio.Task[None]] = []
        self._unsub_tracking: CALLBACK_TYPE | None = None
        self._unsub_stop: CALLBACK_TYPE | None = None
        self._tracked: set[str] = set()
        # Pending ``_async_observe`` tasks; awaited before the final save.
        self._observe_tasks: set[asyncio.Task[None]] = set()
        self._unloading = False
        # Change counter of the persisted document; a save is scheduled only when
        # it moved since the last scheduled save.
        self._data_version = 0
        self._saved_version = 0
        # The open-absence buffer changed since the last save (flushed on a timer).
        self._buffer_dirty = False
        self._unsub_flush: CALLBACK_TYPE | None = None
        # Stored data of persons no longer configured: kept so re-adding restores them.
        self._stored_other_persons: dict[str, Any] = {}
        self._quarantine: dict[str, list[Any]] = {}  # unreadable person blocks, kept
        # House co-arrival share (spec §4.8): learnt from the closed absences of all
        # the persons (``house.CoArrivalLearner``, the rule of the warm-up and the
        # replay too), counted up to ``until`` (persisted with the counts).
        self._co = CoArrivalLearner(until=dt_util.utcnow().timestamp())
        self._colocation_failed = False  # logged once
        # Counted once from the stored absences (a store written before 0.7.0); live
        # counting resumes from where the warm-up stopped.
        self._co_warm_owed = False
        # What the exclusions changed in the counts, per person whose exclusion it was
        # (joint, total): kept apart from the counts so an include takes back exactly
        # what its exclude took, and a reset of the person forgets its own.
        self._co_shift: dict[str, tuple[int, int]] = {}
        self._inputs = InputDiagnostics(hass, entry.entry_id)
        # Platforms adding the entities of persons added live (``async_sync_persons``)
        self._entity_adders: list[Callable[[list[str]], None]] = []
        # Live entities per person, removed with the person
        self._person_entities: dict[str, set[Any]] = {}
        self._sync_lock = asyncio.Lock()  # one person-subentry change at a time

    # ------------------------------------------------------------------ helpers
    @property
    def co_arrival(self) -> CoArrival:
        """The co-arrival counts behind the house's rho (exclusions applied)."""
        co = self._co.co
        dj = sum(j for j, _n in self._co_shift.values())
        dn = sum(n for _j, n in self._co_shift.values())
        if not dj and not dn:
            return co
        total = max(co.total + dn, 0)
        return CoArrival(joint=min(max(co.joint + dj, 0), total), total=total)

    @property
    def home_zone(self) -> HomeZone | None:
        """Current home zone geometry."""
        return HomeZone.from_state(self.hass.states.get(self.home_zone_id))

    def person_name(self, person_id: str) -> str:
        """Friendly name of a person."""
        state = self.hass.states.get(person_id)
        return state.name if state else person_id.split(".", 1)[1].replace("_", " ").title()

    def config_of(self, person_id: str) -> ModelConfig:
        """The model settings of a person (the house's, with their trip override)."""
        person = self.person_configs.get(person_id)
        if person is None or person.trip_hours is None:
            return self.model_config
        return replace(self.model_config, trip_absence_hours=person.trip_hours)

    def _sources(self, person_id: str | None) -> list[tuple[Iterable[str], Iterable[str], bool]]:
        """(calendars, sensors, inverted) of the house, then of the person."""
        sources = [(self.day_type_calendars, self.day_type_sensors, self.day_type_inverted)]
        person = self.person_configs.get(person_id) if person_id else None
        if person is not None and (person.calendars or person.sensors):
            sources.append((person.calendars, person.sensors, person.inverted))
        return sources

    def is_rest_day(self, person_id: str | None = None) -> bool:
        """The rest flag now (``daytype.is_rest_day``): the house's day-type sources,
        OR-ed with the person's own when one is given."""
        workdays: list[bool | None] = []
        events: list[bool] = []
        for calendars, sensors, inverted in self._sources(person_id):
            for entity_id in sensors:
                state = self.hass.states.get(entity_id)
                value = state.state if state is not None else None
                if value not in (STATE_ON, STATE_OFF):  # unknown, unavailable: says nothing
                    workdays.append(None)
                else:
                    workdays.append((value == STATE_ON) != inverted)
            events += [self.hass.states.is_state(c, STATE_ON) for c in calendars]
        return is_rest_day(events, workdays)

    @staticmethod
    def _trackers_of(state: State | None) -> tuple[str, ...]:
        if state is None:
            return ()
        trackers = list(state.attributes.get("device_trackers") or [])
        if (source := state.attributes.get("source")) and source not in trackers:
            trackers.append(source)
        return tuple(str(t) for t in trackers)

    @callback
    def _mark_changed(self) -> None:
        """Record that the persisted document changed."""
        self._data_version += 1

    async def _async_model_job(self, runtime: PersonRuntime, func: Any, *args: Any) -> Any:
        """Run one model call in the executor under the person lock.

        A cancelled caller (unload, shutdown) must not release the lock while the job
        still mutates the model in its thread: the lock is held until it finished.
        """
        async with runtime.lock:
            future = self.hass.async_add_executor_job(func, *args)
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                while not future.done():
                    try:
                        await asyncio.wait([future])
                    except asyncio.CancelledError:
                        continue
                if not future.cancelled() and (err := future.exception()) is not None:
                    # Retrieved so asyncio does not log "Future exception was never
                    # retrieved"; the caller is gone, so it is logged here.
                    _LOGGER.warning("Model job failed after its caller was cancelled: %r", err)
                raise

    # ------------------------------------------------------------------ setup

    def _quarantine_block(self, person_id: str, block: Any, reason: object) -> None:
        """Keep an unreadable stored person block under ``quarantine``.

        Never let the next save overwrite the permanent history: the raw block is
        preserved on every save (newest last, at most ``QUARANTINE_MAX_BLOCKS``).
        """
        blocks = self._quarantine.setdefault(person_id, [])
        blocks.append(block)
        del blocks[:-QUARANTINE_MAX_BLOCKS]
        self._mark_changed()
        async_raise_unreadable_person(self.hass, self.config_entry.entry_id, person_id)
        _LOGGER.error(
            "Stored episodes of %s are unreadable (%s): starting over from the "
            "recorder history; the stored block is kept under %r in the store",
            person_id,
            reason,
            QUARANTINE_KEY,
        )

    async def _async_setup(self) -> None:
        """Load stored models, catch up presence, subscribe, bootstrap history."""
        # Registered first so a failed first refresh never leaks listeners.
        self.config_entry.async_on_unload(self._async_unsubscribe)
        stored = await self.storage.async_load()
        stored_persons: dict[str, Any] = stored.get("persons", {})
        self._stored_other_persons = {
            pid: pdata for pid, pdata in stored_persons.items() if pid not in self.person_ids
        }
        house = stored.get(HOUSE_KEY)
        if isinstance(house, dict) and "co" in house:
            until = house.get("u")
            self._co = CoArrivalLearner(
                co=CoArrival.from_dict(house.get("co")),
                until=float(until)
                if isinstance(until, int | float)
                and not isinstance(until, bool)
                and math.isfinite(until)
                else dt_util.utcnow().timestamp(),
            )
            shifts = house.get("x")
            for pid, shift in shifts.items() if isinstance(shifts, dict) else ():
                if (
                    isinstance(shift, list)
                    and len(shift) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in shift)
                ):
                    self._co_shift[str(pid)] = (shift[0], shift[1])
        else:
            self._co_warm_owed = True
        quarantine = stored.get(QUARANTINE_KEY)
        self._quarantine = {
            pid: list(blocks)
            for pid, blocks in (quarantine.items() if isinstance(quarantine, dict) else ())
            if isinstance(blocks, list)
        }
        to_bootstrap: list[str] = []
        to_rescore: list[str] = []
        for person_id in self.person_ids:
            bootstrap, rescore = await self._async_load_person(
                person_id, stored_persons.get(person_id)
            )
            if bootstrap:
                to_bootstrap.append(person_id)
            if rescore:
                to_rescore.append(person_id)
        self._async_subscribe()
        self._unsub_stop = self.hass.bus.async_listen_once(
            EVENT_HOMEASSISTANT_STOP, self._async_handle_stop
        )
        self._unsub_flush = async_track_time_interval(
            self.hass, self._async_flush_buffer, timedelta(minutes=BUFFER_FLUSH_MINUTES)
        )
        # Replayed once the entry is set up (``async_start_rescore``): the first
        # refresh needs the person locks the replay would hold.
        self._to_rescore = to_rescore
        if to_bootstrap or self._co_warm_owed:
            self._background.append(
                self.config_entry.async_create_background_task(
                    self.hass, self._async_bootstrap(to_bootstrap), f"{DOMAIN}_bootstrap"
                )
            )
        self._async_check_inputs()

    async def _async_load_person(self, person_id: str, pdata: Any) -> tuple[bool, bool]:
        """Build a person's runtime from their stored block (setup, or a person added
        live): ``(bootstrap owed, replay owed)``."""
        if pdata is not None and not isinstance(pdata, dict):
            self._quarantine_block(person_id, pdata, "not a mapping")
        if not isinstance(pdata, dict):
            pdata = {}
        presence = pdata.get("presence")
        if not isinstance(presence, dict):
            presence = {}
        config = self.config_of(person_id)
        model: PersonModel | None = None
        if pdata:
            try:
                model = await self.hass.async_add_executor_job(_load_model, pdata, config)
            except (KeyError, TypeError, ValueError, AttributeError) as err:
                self._quarantine_block(person_id, pdata, err)
        is_home = presence.get("is_home")
        runtime = PersonRuntime(
            entity_id=person_id,
            slug=person_id.split(".", 1)[1],
            model=model or create_model(config),
            mode=pdata.get("mode") if pdata.get("mode") in MODES else MODE_AUTO,
            is_home=is_home if isinstance(is_home, bool) else None,
            left_at=from_epoch(presence.get("left_at")),
            event_left_at=from_epoch(presence.get("event_left_at")),
            bootstrapped=bool(pdata.get("bootstrapped")),
        )
        # The stored scores may need a replay (migration, horizon change): saved.
        if model is not None and model.version:
            self._mark_changed()
        rescore = model is not None and model.needs_rescore()
        await self._async_model_job(runtime, _take_snapshot, runtime)
        # Bootstrap until it has really succeeded once: a failed or interrupted first
        # bootstrap must not leave the person on an empty model forever. Re-merging is
        # safe (episodes are de-duplicated by departure time).
        # A person without learnt GPS counts (migrated from v0.4: no ``gps`` block,
        # D2) is bootstrapped too: the recorder-only merge is idempotent and warms
        # the fresh counts from the recorded fixes (spec §4.3 step 4).
        bootstrap = model is None or not runtime.bootstrapped or runtime.model.gps_warm_pending
        self.persons[person_id] = runtime
        state = self.hass.states.get(person_id)
        runtime.trackers = self._trackers_of(state)
        if state is not None:
            transition = self._handle_presence(runtime, state, at_setup=True)
            if transition is not None:
                await self._async_feed_transition(runtime, transition, self.is_rest_day(person_id))
            fix = state_to_fix(state, self.home_zone)
            if fix is not None and runtime.is_home is False and self._uses_gps(person_id):
                runtime.add_fix(fix)
        return bootstrap, rescore

    def _uses_gps(self, person_id: str) -> bool:
        person = self.person_configs.get(person_id)
        return person is None or person.gps

    # ------------------------------------------------------------ live persons
    @callback
    def async_add_entity_adder(self, adder: Callable[[list[str]], None]) -> None:
        """A platform's way to add the entities of persons added live."""
        self._entity_adders.append(adder)

    @callback
    def async_track_person_entity(self, person_id: str, entity: Any, add: bool) -> None:
        """Person entities register while in Home Assistant (removed with the person)."""
        entities = self._person_entities.setdefault(person_id, set())
        if add:
            entities.add(entity)
        else:
            entities.discard(entity)

    async def async_sync_persons(self, configs: dict[str, PersonConfig]) -> None:
        """Apply the person subentries live (spec §4.10): a removed person stops (their
        stored data is kept), an added one starts (from their stored data if any), a
        changed one restarts; nobody else's model is touched."""
        async with self._sync_lock:
            if self._unloading:
                return
            old = self.person_configs
            gone = [p for p in old if configs.get(p) != old[p]]
            new = [p for p in configs if old.get(p) != configs[p]]
            if not gone and not new and list(configs) == self.person_ids:
                return
            for person_id in gone:
                await self._async_remove_person(person_id)
            self.person_configs = dict(configs)
            self.person_ids = list(configs)
            if new:
                await self._async_add_persons(new)
            self.persons = {p: self.persons[p] for p in self.person_ids if p in self.persons}
            self._schedule_save()
            if not self._unloading:
                await self.async_refresh()

    async def _async_remove_person(self, person_id: str) -> None:
        """Stop a person: entities removed, data kept in the store (``_stored_other``)."""
        async with self._lock:
            runtime = self.persons.pop(person_id, None)
            if runtime is None:
                return
            # Kept at once (a save meanwhile must not drop the person), then refreshed.
            self._stored_other_persons[person_id] = self._person_block(runtime)
            self.last_predictions.pop(person_id, None)
            self._mark_changed()
        self._async_subscribe()
        for entity in list(self._person_entities.pop(person_id, ())):
            await entity.async_remove()
        async with runtime.rescoring:  # a replay running for the person ends first
            await self._async_model_job(runtime, self._snapshot, runtime)
        self._stored_other_persons[person_id] = self._person_block(runtime)
        self._mark_changed()
        _LOGGER.debug("Stopped %s (stored data kept)", person_id)

    async def _async_add_persons(self, person_ids: list[str]) -> None:
        """Start persons added live; their entities are added by the platforms."""
        to_bootstrap: list[str] = []
        to_rescore: list[str] = []
        async with self._lock:
            for person_id in person_ids:
                bootstrap, rescore = await self._async_load_person(
                    person_id, self._stored_other_persons.pop(person_id, None)
                )
                if bootstrap:
                    to_bootstrap.append(person_id)
                if rescore:
                    to_rescore.append(person_id)
                self._mark_changed()
        self._async_subscribe()
        for adder in self._entity_adders:
            adder(person_ids)
        if to_bootstrap:
            self._background.append(
                self.config_entry.async_create_background_task(
                    self.hass, self._async_bootstrap(to_bootstrap), f"{DOMAIN}_bootstrap"
                )
            )
        if to_rescore:
            self._background.append(
                self.config_entry.async_create_background_task(
                    self.hass, self._async_rescore_stored(to_rescore), f"{DOMAIN}_rescore"
                )
            )
        self._async_check_inputs()

    async def _async_bootstrap(self, person_ids: list[str]) -> None:
        """Merge the recorder history of ``person_ids``, then warm the co-arrival
        share from the stored absences if it is owed."""
        if person_ids:
            await self.async_retrain(person_ids, bootstrap=True)
        if self._co_warm_owed:
            await self._async_warm_co_arrival()

    async def _async_warm_co_arrival(self) -> None:
        """Count the co-arrivals of the stored absences (snapshot rule, Phase 3).

        The snapshots (never mutated: a changed model builds new ones) are taken under
        the lock with the horizon they settle (``_warm_horizon``), counted in the
        executor without any lock, and applied under the lock; the live counting
        resumes from that horizon, so nothing is counted twice or lost.
        """
        if self._unloading:
            return
        async with self._lock:
            snapshots = {pid: rt.snapshot or {} for pid, rt in self.persons.items()}
            taken = {pid: rt.snapshot_at for pid, rt in self.persons.items()}
            until = _warm_horizon(snapshots, taken, dt_util.utcnow().timestamp())
        learner = CoArrivalLearner(until=until)
        stored = [
            snap
            for snap in snapshots.values()
            if isinstance(snap.get("episodes"), dict) and snap["episodes"].get("l")
        ]
        if len(stored) > 1:  # else no house history to count
            try:
                learner = await self.hass.async_add_executor_job(
                    _warm_co_arrival,
                    {p: snap.get("episodes") for p, snap in snapshots.items()},
                    until,
                )
            except Exception as err:  # noqa: BLE001  # the house must not fail the setup
                _LOGGER.warning("Counting the stored co-arrivals failed (%r): learnt live", err)
                learner = CoArrivalLearner(until=until)
        async with self._lock:
            if self._unloading or not self._co_warm_owed:
                return
            learner.together = self._co.together  # GPS sightings meanwhile
            self._co, self._co_warm_owed = learner, False
            self._co_shift = {}  # the warm-up counts without the excluded absences
            self._mark_changed()
        self._schedule_save()  # the next update serves the new share

    @callback
    def async_start_rescore(self) -> None:
        """Start the replay of the stored maturity windows that need it (after setup)."""
        to_rescore, self._to_rescore = self._to_rescore, []
        if to_rescore:
            self._background.append(
                self.config_entry.async_create_background_task(
                    self.hass, self._async_rescore_stored(to_rescore), f"{DOMAIN}_rescore"
                )
            )

    async def async_wait_rescore(self) -> None:
        """Wait for the background replays started so far (tests, diagnostics).

        Each one ends with a refresh, so the entities show the replayed scores. A task
        cancelled by an unload (or failed) is waited for without raising.
        """
        while self._background:
            await asyncio.wait([self._background.pop(0)])

    async def _async_rescore_stored(self, person_ids: list[str]) -> None:
        """Replay the maturity window of the stored models that need it (after setup).

        Seconds per person at a few thousand episodes (more on a small board), so it
        does not hold up the setup, and it holds no lock while it runs
        (``_async_rescore``): the entities show the stored records meanwhile.
        """
        changed = False
        for person_id in person_ids:
            runtime = self.persons.get(person_id)
            if runtime is None or self._unloading:
                continue
            try:
                changed |= await self._async_rescore(runtime)
            except Exception as err:  # noqa: BLE001  # one person must not stop the rest
                _LOGGER.warning(
                    "Replay of the scores of %s failed (%r): kept as stored", person_id, err
                )
        if changed and not self._unloading:
            self._schedule_save()
            await self.async_refresh()  # not debounced: publish the replayed scores now

    async def _async_rescore(self, runtime: PersonRuntime, full: bool = False) -> bool:
        """Rebuild a person's score window on a snapshot, outside the locks.

        The model is copied under the locks (``rescore_job``), replayed in the executor
        without any lock (``run_rescore``), and the result applied under the locks if
        the store did not change meanwhile; otherwise once more from a new snapshot,
        then the person stays stale until the next start. True when applied.

        One replay per person at a time: a second request records a full replay as
        owed (the running one picks it up on its retry) and waits; then it replays only
        what is still owed.
        """
        if runtime.rescoring.locked() and full:
            async with self._lock:
                await self._async_model_job(runtime, runtime.model.owe_full_rescore)
        async with runtime.rescoring:
            return await self._async_rescore_once(runtime, full)

    async def _async_rescore_once(self, runtime: PersonRuntime, full: bool) -> bool:
        for _ in range(2):
            if self._unloading:
                return False
            async with self._lock:
                if self._unloading:
                    return False
                job = await self._async_model_job(runtime, runtime.model.rescore_job, full)
            if job is None:
                return False
            result = await self.hass.async_add_executor_job(run_rescore, job)
            async with self._lock:
                if self._unloading:
                    return False
                applied = await self._async_model_job(
                    runtime, runtime.model.apply_rescore, job, result
                )
                if applied:
                    self._mark_changed()
                    await self._async_snapshot_dirty([runtime.entity_id])
                    return True
        _LOGGER.debug("Scores of %s changed during the replay: left stale", runtime.entity_id)
        return False

    @callback
    def _async_subscribe(self) -> None:
        """(Re)subscribe to persons and their device trackers."""
        entities = set(self.persons)
        for runtime in self.persons.values():
            entities.update(runtime.trackers)
        if entities == self._tracked and self._unsub_tracking:
            return
        if self._unsub_tracking:
            self._unsub_tracking()
        self._tracked = entities
        self._unsub_tracking = async_track_state_change_event(
            self.hass, sorted(entities), self._async_handle_state_event
        )

    @callback
    def _async_unsubscribe(self) -> None:
        """Remove every listener (idempotent)."""
        if self._unsub_tracking:
            self._unsub_tracking()
            self._unsub_tracking = None
        self._tracked = set()
        if self._unsub_stop:
            self._unsub_stop()
            self._unsub_stop = None
        if self._unsub_flush:
            self._unsub_flush()
            self._unsub_flush = None

    @callback
    def _async_flush_buffer(self, _now: datetime) -> None:
        """Timer: persist the open-absence buffers if they moved."""
        if self._buffer_dirty:
            self._schedule_save(force=True)

    async def _async_handle_stop(self, _event: Event) -> None:
        """Home Assistant stops: refresh changed snapshots; Store writes on final write."""
        self._unsub_stop = None  # listen_once already removed itself
        await self._async_wait_observers()
        await self._async_snapshot_dirty()
        self._schedule_save(force=True)

    async def _async_wait_observers(self) -> None:
        """Let pending observations reach the models before a final save."""
        if not (pending := set(self._observe_tasks)):
            return
        _done, not_done = await asyncio.wait(pending, timeout=OBSERVE_FLUSH_TIMEOUT)
        if not_done:
            _LOGGER.warning(
                "%d presence observations still pending at shutdown; not persisted",
                len(not_done),
            )

    async def async_unload(self) -> None:
        """Stop listening and persist everything."""
        self._unloading = True
        self._async_unsubscribe()
        await self._async_wait_observers()
        async with self._lock:
            await self._async_snapshot_dirty()
        await self.storage.async_save(self._store_data())
        self._saved_version = self._data_version

    # ------------------------------------------------------------------ events

    @callback
    def _async_handle_state_event(self, event: Event[EventStateChangedData]) -> None:
        entity_id = event.data["entity_id"]
        new_state = event.data["new_state"]
        if new_state is None:
            return
        zone = self.home_zone
        new_fix = False
        if (runtime := self.persons.get(entity_id)) is not None:
            trackers = self._trackers_of(new_state)
            if trackers != runtime.trackers:
                runtime.trackers = trackers
                self._async_subscribe()
            transition = self._handle_presence(runtime, new_state)
            if transition is not None:
                task = self.config_entry.async_create_task(
                    self.hass,
                    self._async_observe(runtime, transition, self.is_rest_day(entity_id)),
                )
                self._observe_tasks.add(task)
                task.add_done_callback(self._observe_tasks.discard)
        fix = state_to_fix(new_state, zone)
        if fix is not None:
            for runtime in self.persons.values():
                # Fixes only matter during an absence (cleared again on arrival).
                if (
                    runtime.is_home is False
                    and self._uses_gps(runtime.entity_id)
                    and (entity_id == runtime.entity_id or entity_id in runtime.trackers)
                    and runtime.add_fix(fix)
                ):
                    new_fix = True
        if new_fix:
            self.config_entry.async_create_task(self.hass, self.async_request_refresh())

    @callback
    def _handle_presence(
        self, runtime: PersonRuntime, state: State, at_setup: bool = False
    ) -> PresenceTransition | None:
        """Track home/away changes; return the transition to feed to the model."""
        is_home = state_is_home(state, self.home_zone_id, self.home_zone)
        if is_home is None or is_home == runtime.is_home:
            return None
        previous = runtime.is_home
        # last_changed is exact for state changes (and across restarts); coordinate
        # based detection (non-default zones) only moves last_updated.
        ts = state.last_changed if previous is None or at_setup else state.last_updated
        runtime.is_home = is_home
        runtime.left_at = None if is_home else ts
        self._mark_changed()
        if previous is None:
            return None
        return PresenceTransition(ts=ts, is_home=is_home)

    # ------------------------------------------------------------------ co-arrival
    def _colocated(self, tracks: dict[str, Any], now: datetime) -> set[frozenset[str]]:
        """The co-located pairs now (remembered for the co-arrival rule); a failure of
        the test is no co-location, logged once at debug level (no coordinates)."""
        try:
            pairs = colocated_pairs(tracks, now)
        except Exception as err:  # noqa: BLE001  # the house must not fail the update
            if not self._colocation_failed:
                self._colocation_failed = True
                _LOGGER.debug("The co-location test failed (%s): none assumed", type(err).__name__)
            return set()
        self._co.seen_together(pairs, now.timestamp())
        return pairs

    async def _async_co_rows(self, runtime: PersonRuntime) -> tuple[list[Row], float | None] | None:
        """The co-arrival rows of a person whose update failed (None: unreadable, or
        owed to the warm-up): the stored absences do not depend on the prediction."""
        if self._co_warm_owed or self._co.until is None:
            return None
        try:
            return await self._async_model_job(runtime, _co_rows, runtime.model, self._co.until)
        except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
            return None

    @callback
    def _co_advance(self, inputs: dict[str, tuple[list[Row], float | None]], now: datetime) -> None:
        """Count the first arrivals the closed absences now settle (O(episodes)).

        A person whose absences are unknown this time (their update and their rows
        failed) is left out of this step only: the others' counting goes on, as if
        that person were not part of the house meanwhile.
        """
        if self._co_warm_owed or not inputs:
            return  # owed to the warm-up
        until = settled_until(now.timestamp(), (unclosed for _rows, unclosed in inputs.values()))
        if self._co.until is not None and until <= self._co.until:
            return
        if self._co.advance({pid: rows for pid, (rows, _u) in inputs.items()}, until):
            self._mark_changed()  # the horizon is saved with the counts

    async def _async_observe(
        self, runtime: PersonRuntime, transition: PresenceTransition, holiday: bool
    ) -> None:
        async with self._lock:
            await self._async_feed_transition(runtime, transition, holiday)
            if transition.is_home:
                runtime.fixes.clear()
                runtime.last_fix = None
        if not self._unloading:
            await self.async_request_refresh()

    @staticmethod
    def _observe(
        model: PersonModel, transition: PresenceTransition, holiday: bool
    ) -> datetime | None:
        """Feed a presence change (executor); returns the model's absence start."""
        model.observe_transition(transition, holiday)
        return model.away_since

    async def _async_feed_transition(
        self, runtime: PersonRuntime, transition: PresenceTransition, holiday: bool
    ) -> None:
        away_since = await self._async_model_job(
            runtime, self._observe, runtime.model, transition, holiday
        )
        self._mark_changed()
        if (
            not transition.is_home
            and away_since is not None
            and runtime.left_at is not None
            and away_since < runtime.left_at
        ):
            # Left again right after a brief home blip: the same absence goes on.
            runtime.left_at = away_since
            self._mark_changed()

    # ------------------------------------------------------------------ update

    def _compute(self, runtime: PersonRuntime, model_input: ModelInput | None) -> _Computed:
        """Run the model (executor, under runtime.lock). ``None`` input = state unknown.

        While away, the served probability is recorded at each 10-min landmark of the
        absence (``PersonModel.observe_landmark``); the score record is built when the
        absence closes. Past the trip hours (on trip by the clock) no landmark is
        recorded (``observe_landmark``).
        """
        model = runtime.model
        now = model_input.now if model_input is not None else dt_util.utcnow()
        prediction: Prediction | None = None
        arrival: ArrivalDistribution | None = None
        if model_input is not None:
            model.resolve(model_input.now, model_input.is_home)
            prediction = model.predict(model_input)
            model.observe_gps(model_input, prediction)
            if not model_input.is_home:
                arrival = prediction.distribution
                q25 = arrival.quantile(0.25) if arrival is not None else None
                # On a trip by the 36 h clock the model records no landmark; on one by
                # the feasibility bound only, what was served is scored (fix round 1).
                model.observe_landmark(now, prediction.probability, q25)
        maturity = model.maturity(self.return_threshold)
        durable = model.version != runtime.snapshot_version
        buffered = model.buffer_version != runtime.snapshot_buffer
        if durable or buffered:
            _take_snapshot(runtime)
        since = None if self._co_warm_owed else self._co.until
        rows, unclosed = _co_rows(model, since) if since is not None else (None, None)
        return _Computed(prediction, maturity, durable, buffered, arrival, rows, unclosed)

    @staticmethod
    def _snapshot(runtime: PersonRuntime) -> bool:
        """Refresh the snapshot of a changed model (executor, under runtime.lock)."""
        model = runtime.model
        if (
            runtime.snapshot is None
            or model.version != runtime.snapshot_version
            or model.buffer_version != runtime.snapshot_buffer
        ):
            _take_snapshot(runtime)
            return True
        return False

    async def _async_snapshot_dirty(self, person_ids: list[str] | None = None) -> None:
        """Refresh snapshots of changed models, one person (lock) at a time."""
        for person_id in person_ids or list(self.persons):
            runtime = self.persons.get(person_id)
            if runtime is None:  # removed meanwhile
                continue
            if await self._async_model_job(runtime, self._snapshot, runtime):
                self._mark_changed()

    @staticmethod
    def _reset_model(runtime: PersonRuntime) -> None:
        """Reset a model (executor, under runtime.lock)."""
        runtime.model.reset()
        _take_snapshot(runtime)

    def _effective_mode(self, runtime: PersonRuntime, maturity: float) -> str:
        if runtime.mode != MODE_AUTO:
            return runtime.mode
        if runtime.effective_mode == MODE_LIVE:
            threshold = self.maturity_threshold - MATURITY_HYSTERESIS
        else:
            threshold = self.maturity_threshold
        return MODE_LIVE if maturity >= threshold else MODE_LEARNING

    def _is_returning(self, runtime: PersonRuntime, prediction: Prediction | None) -> bool:
        """Returning with off-hysteresis (stays on until p < threshold - 0.05)."""
        if prediction is None or runtime.is_home is not False:
            return False
        threshold = self.return_threshold
        if runtime.returning:
            threshold -= RETURNING_OFF_HYSTERESIS
        return prediction.probability >= threshold

    async def _async_update_data(self) -> HRPData:
        now = dt_util.utcnow()
        results: dict[str, PersonResult] = {}
        failures: dict[str, Exception] = {}
        co_inputs: dict[str, tuple[list[Row], float | None]] = {}
        async with self._lock:
            for person_id, runtime in self.persons.items():
                runtime.prune_fixes(now)
                is_home = runtime.is_home
                model_input = (
                    None
                    if is_home is None
                    else ModelInput(
                        now=now,
                        is_home=is_home,
                        left_at=None if is_home else runtime.left_at,
                        is_holiday=self.is_rest_day(person_id),
                        fixes=tuple(runtime.fixes),
                        last_fix=runtime.last_fix,
                    )
                )
                try:
                    computed: _Computed = await self._async_model_job(
                        runtime, self._compute, runtime, model_input
                    )
                except (ArithmeticError, KeyError, TypeError, ValueError) as err:
                    # Isolate the failure: only this person's entities go unavailable.
                    failures[person_id] = err
                    if runtime.last_error != str(err):
                        runtime.last_error = str(err)
                        _LOGGER.warning("Prediction failed for %s: %s", person_id, err)
                    if (rows := await self._async_co_rows(runtime)) is not None:
                        co_inputs[person_id] = rows  # the store still counts
                    continue
                if runtime.last_error is not None:
                    _LOGGER.info("Prediction for %s works again", person_id)
                    runtime.last_error = None
                if computed.durable:
                    self._mark_changed()
                elif computed.buffered:
                    self._buffer_dirty = True
                prediction = computed.prediction
                if prediction is not None:
                    self.last_predictions[person_id] = prediction
                else:
                    self.last_predictions.pop(person_id, None)
                runtime.effective_mode = self._effective_mode(runtime, computed.maturity.maturity)
                returning = self._is_returning(runtime, prediction)
                result = PersonResult(
                    entity_id=person_id,
                    slug=runtime.slug,
                    name=self.person_name(person_id),
                    is_home=is_home,
                    prediction=prediction,
                    maturity=computed.maturity,
                    mode=runtime.mode,
                    effective_mode=runtime.effective_mode,
                    returning=returning,
                    reason=(
                        build_reason(prediction, runtime.left_at if not is_home else None)
                        if prediction is not None
                        else REASON_STATE_UNKNOWN
                    ),
                    arrival=computed.arrival,
                    left_at=runtime.left_at if is_home is False else None,
                    arrival_now=now if computed.arrival is not None else None,
                )
                if returning and self._should_fire(runtime, now):
                    self._fire_return_event(result)
                runtime.returning = returning
                if returning:
                    runtime.below_since = None
                elif runtime.below_since is None:
                    runtime.below_since = now
                results[person_id] = result
                if computed.co_rows is not None:
                    co_inputs[person_id] = (computed.co_rows, computed.unclosed)
        if failures and not results:
            person_id, err = next(iter(failures.items()))
            raise UpdateFailed(
                translation_domain=DOMAIN,
                translation_key="update_failed",
                translation_placeholders={"person": person_id, "error": str(err)},
            ) from err
        self._schedule_save()
        together = self._colocated(
            {
                pid: self.persons[pid].fixes
                for pid, r in results.items()
                if r.is_home is False and r.arrival is not None
            },
            now,
        )
        self._co_advance(co_inputs, now)
        house = self._aggregate(
            results,
            list(failures),
            now=now,
            arrival_quantile=self.arrival_quantile,
            horizon_minutes=self.model_config.horizon_minutes,
            rho=self.co_arrival.rho(),
            colocated=together,
            announced=self.announced_return,
        )
        self._clear_announced_on_arrival(house, now)
        self._async_check_inputs()
        return HRPData(persons=results, house=house)

    @callback
    def _clear_announced_on_arrival(self, house: HouseResult, now: datetime) -> None:
        """The announced return clears itself when someone arrives into the empty
        house (spec §4.5), or once it is past with someone home. Set while somebody
        is home, it waits for the house to empty first."""
        announced = self.announced_return
        if announced is None:
            return
        if not house.occupied:
            if self.announced_armed_at is None:
                self.announced_armed_at = now
            return
        previous = self.data.house if self.data is not None else None
        arrived = (
            previous is not None and not previous.occupied and previous.probability is not None
        )
        if arrived or announced <= now:
            self.announced_return = self.announced_set_at = self.announced_armed_at = None

    async def async_set_announced_return(
        self,
        value: datetime | None,
        set_at: datetime | None = None,
        armed_at: datetime | None = None,
    ) -> None:
        """Set (or clear, None) the announced return (``datetime.house_expected_return``).
        A new value is armed again by the next update that sees the house empty."""
        self.announced_return = dt_util.as_utc(value) if value is not None else None
        self.announced_set_at = (set_at or dt_util.utcnow()) if value is not None else None
        self.announced_armed_at = armed_at if value is not None else None
        if self.data is not None:
            await self.async_refresh()

    async def async_restore_announced_return(
        self, value: datetime, set_at: datetime | None, armed_at: datetime | None
    ) -> None:
        """Restore the announced return after a restart, unless it went stale meanwhile:
        its time is past, or someone came home after it was armed (the arrival that
        would have cleared it may have happened while Home Assistant was down). Never
        armed, an arrival does not clear it live either, so it is kept."""
        value = dt_util.as_utc(value)
        stale = value <= dt_util.utcnow()
        if not stale and armed_at is not None:
            for runtime in self.persons.values():
                arrived = await self._async_model_job(runtime, runtime.model.last_arrival)
                if arrived is not None and arrived > armed_at:
                    stale = True
                    break
        if stale:
            _LOGGER.debug("Restored announced return %s is stale: cleared", value)
            return
        await self.async_set_announced_return(value, set_at, armed_at)

    @callback
    def _async_check_inputs(self) -> None:
        """Repair issues for the input problems (``repairs.InputDiagnostics``)."""
        self._inputs.async_check(
            [p for p in self.person_ids if self._uses_gps(p)],
            self.home_zone_id,
            self.home_zone is not None,
        )

    @callback
    def _should_fire(self, runtime: PersonRuntime, now: datetime) -> bool:
        """One return event per absence (keyed on left_at, persisted across restarts),
        re-armed when the probability stayed below the threshold for
        ``EVENT_REARM_MINUTES`` in the same absence (an early false alarm no longer
        swallows the event of the real return)."""
        if runtime.left_at is None:
            return not runtime.returning  # unknown departure: rising edge only
        if runtime.event_left_at == runtime.left_at:
            below = runtime.below_since
            return (
                not runtime.returning
                and below is not None
                and below >= runtime.left_at
                and now - below >= timedelta(minutes=EVENT_REARM_MINUTES)
            )
        runtime.event_left_at = runtime.left_at
        self._mark_changed()
        return True

    def _fire_return_event(self, result: PersonResult) -> None:
        prediction = result.prediction
        if prediction is None:
            return
        eta = prediction.eta
        data = {
            "person": result.entity_id,
            "name": result.name,
            "probability": round(prediction.probability, 3),
            "eta": eta.isoformat() if eta else None,
            "mode": result.effective_mode,
            "advisory": result.advisory,
        }
        self.hass.bus.async_fire(EVENT_RETURN_DETECTED, data)
        self.hass.bus.async_fire(LEGACY_EVENT_RETURN_DETECTED, data)

    @staticmethod
    def _aggregate(
        results: dict[str, PersonResult],
        failed: list[str] | None = None,
        *,
        now: datetime | None = None,
        arrival_quantile: float = DEFAULT_ARRIVAL_QUANTILE,
        horizon_minutes: float = DEFAULT_HORIZON_MINUTES,
        rho: float = 0.0,
        colocated: set[frozenset[str]] | None = None,
        announced: datetime | None = None,
    ) -> HouseResult:
        """The house from the persons' results: one distribution for the persons away
        (``house_distribution``), every house number read from it.

        ``announced``: the announced return; while nobody is home and it lies ahead,
        it is that distribution (a step at it), so the probability, the ETA, the next
        arrival and the expected absence all follow it (``source: announced``).
        """
        persons_home = [pid for pid, r in results.items() if r.is_home is True]
        away = {
            pid: r.prediction
            for pid, r in results.items()
            if r.is_home is False and r.prediction is not None
        }
        unknown = [pid for pid, r in results.items() if r.state_unknown] + list(failed or [])
        returning = [pid for pid, r in results.items() if r.returning]
        arrival_persons = {
            pid: r.arrival
            for pid, r in results.items()
            if r.is_home is False and r.arrival is not None
        }
        colocated = {pair for pair in colocated or () if pair <= arrival_persons.keys()}
        announced_minutes = (
            (announced - now).total_seconds() / 60.0
            if announced is not None and now is not None and announced > now and not persons_home
            else None
        )
        dist = (
            house_distribution(arrival_persons, rho, colocated, announced_minutes)
            if arrival_persons
            else None
        )
        away_probability = dist.cdf(horizon_minutes) if dist is not None else 0.0
        probability: float | None
        if persons_home:
            probability = 1.0
        elif dist is not None:
            probability = away_probability
        else:
            probability = None
        candidates: list[tuple[str | None, float, datetime | None]] = sorted(
            (
                (pid, p.probability, p.eta)
                for pid, p in away.items()
                if p.probability >= HOUSE_ETA_MIN_PROBABILITY
            ),
            key=lambda c: (c[2] is None, c[2] or datetime.min, c[0]),
        )
        next_eta = eta_person = None
        if dist is not None and now is not None and away_probability >= HOUSE_ETA_MIN_PROBABILITY:
            median = dist.quantile(0.5)
            if median is not None:
                next_eta = now + timedelta(minutes=median)
                # the person most likely home by then
                eta_person = max(
                    sorted(arrival_persons), key=lambda p: arrival_persons[p].cdf(median)
                )
        if away:
            # away_probability, candidates and next ETA come from every away person:
            # live only when none of them is still learning.
            live = all(results[pid].effective_mode == MODE_LIVE for pid in away)
        else:
            known = [pid for pid in results if pid not in unknown]
            mode_source = returning or known or list(results)
            live = any(results[pid].effective_mode == MODE_LIVE for pid in mode_source)
        mode = MODE_LIVE if live else MODE_LEARNING
        in_force = announced_minutes is not None and dist is not None
        if in_force:
            # The user's announcement, not a model: the house publishes it as a live,
            # non-advisory return at that time, beyond the horizon and without the
            # 25 % gate, as an ``announced`` candidate. The live persons' own
            # candidates stay beside it (a partner coming back early with GPS still
            # pre-heats), except a trip predicted from habits only: that is the
            # prediction the announcement overrides. Learning persons stay out, so
            # the forced ``live`` does not let them past "act only in live mode".
            mode = MODE_LIVE
            next_eta, eta_person = announced, None
            candidates = sorted(
                [c for c in candidates if _kept_while_announced(results[c[0]])]
                + [(ANNOUNCED_CANDIDATE, 1.0, announced)],
                key=lambda c: (c[2] is None, c[2] or datetime.min, c[0] or ""),
            )
        house_arrival = None if persons_home else dist
        lefts = [r.left_at for r in results.values() if r.is_home is False and r.left_at]
        empty_since = max(lefts) if lefts and not persons_home and not unknown else None
        return HouseResult(
            probability=probability,
            occupied=bool(persons_home),
            persons_home=persons_home,
            returning_persons=returning,
            next_eta=next_eta,
            mode=mode,
            away_probability=away_probability,
            eta_person=eta_person,
            persons_unknown=unknown,
            candidates=candidates,
            arrival=house_arrival,
            arrival_now=now if house_arrival is not None else None,
            arrival_quantile=arrival_quantile,
            arrival_persons=arrival_persons if house_arrival is not None else {},
            empty_since=empty_since,
            rho=rho,
            together=sorted(sorted(pair) for pair in colocated),
            announced=announced if in_force else None,
        )

    # ------------------------------------------------------------------ storage

    def _store_data(self) -> StoredData:
        persons: dict[str, Any] = dict(self._stored_other_persons)
        for pid, rt in self.persons.items():
            persons[pid] = self._person_block(rt)
        data: StoredData = {"schema": STORAGE_SCHEMA, "persons": persons}
        if not self._co_warm_owed:  # 0.6.0 and older ignore it and drop it on save
            data[HOUSE_KEY] = {"co": self._co.co.to_dict(), "u": self._co.until}
            shifts = {pid: list(v) for pid, v in self._co_shift.items() if v != (0, 0)}
            if shifts:  # 0.7.0 ignores it: counts without exclusions
                data[HOUSE_KEY]["x"] = shifts
        if self._quarantine:
            data[QUARANTINE_KEY] = self._quarantine
        return data

    @staticmethod
    def _person_block(rt: PersonRuntime) -> dict[str, Any]:
        """The stored block of a person (from the last snapshot)."""
        return person_block(
            mode=rt.mode,
            is_home=rt.is_home,
            left_at=to_epoch(rt.left_at),
            event_left_at=to_epoch(rt.event_left_at),
            bootstrapped=rt.bootstrapped,
            model=rt.snapshot or {},
        )

    @callback
    def _schedule_save(self, force: bool = False) -> None:
        """Schedule a delayed save when the persisted document changed."""
        if not force and self._data_version == self._saved_version:
            return
        self._saved_version = self._data_version
        self._buffer_dirty = False
        # data_func runs at write time, so later changes are included as well.
        self.storage.async_schedule_save(self._store_data)

    # ------------------------------------------------------------------ actions

    async def async_set_mode(self, person_id: str, mode: str) -> None:
        """Change the selected mode of a person."""
        self.persons[person_id].mode = mode
        self._mark_changed()
        self._schedule_save()
        await self.async_refresh()

    async def async_reset(self, person_id: str) -> None:
        """Forget everything learnt for a person."""
        async with self._lock:
            runtime = self.persons[person_id]
            await self._async_model_job(runtime, self._reset_model, runtime)
            runtime.fixes.clear()
            runtime.last_fix = None
            runtime.returning = False
            runtime.effective_mode = None
            # the person's exclusions went with the episodes: so does their shift
            self._co_shift.pop(person_id, None)
            self._mark_changed()
        self._schedule_save()
        await self.async_refresh()

    async def async_retrain(
        self, person_ids: list[str] | None = None, bootstrap: bool = False
    ) -> None:
        """Merge recorder history into the models (bootstrap or ``retrain`` service)."""
        house_days = await async_load_rest_days(
            self.hass,
            self.day_type_calendars,
            self.day_type_sensors,
            self.day_type_inverted,
            HISTORY_DAYS,
        )
        for person_id in person_ids or list(self.persons):
            runtime = self.persons.get(person_id)
            if runtime is None or self._unloading:  # removed meanwhile
                continue
            holidays = house_days
            if len(sources := self._sources(person_id)) > 1:  # personal sources too
                calendars, sensors, inverted = sources[1]
                own = await async_load_rest_days(
                    self.hass, calendars, sensors, inverted, HISTORY_DAYS
                )
                holidays = sorted(set(house_days) | set(own))
            try:
                transitions, fixes = await async_load_person_history(
                    self.hass, person_id, self.home_zone_id, self.home_zone, HISTORY_DAYS
                )
            except HistoryLoadError as err:
                _LOGGER.warning("%s; will retry on the next start", err)
                continue
            if not self._uses_gps(person_id):
                fixes = []  # GPS off: the recorded fixes are not learnt from either
            _LOGGER.debug(
                "History for %s: %d transitions, %d fixes", person_id, len(transitions), len(fixes)
            )
            changed: int | None = None
            async with self._lock:
                if transitions or fixes:
                    changed = await self._async_model_job(
                        runtime,
                        partial(runtime.model.load_history, rescore=False),
                        transitions,
                        fixes,
                        holidays,
                    )
                    self._mark_changed()
                elif runtime.model.gps_warm_pending:  # nothing recorded to learn from
                    await self._async_model_job(runtime, runtime.model.gps_warm_done)
                    self._mark_changed()
                last = transitions[-1] if transitions else None
                if (
                    last is not None
                    and not last.is_home
                    and runtime.is_home is not True
                    and (
                        runtime.left_at is None
                        # Bootstrap: left_at came from last_changed at boot, which is
                        # the restart time when the absence started earlier.
                        or (bootstrap and last.ts < runtime.left_at)
                    )
                ):
                    runtime.left_at = last.ts
                    self._mark_changed()
                if "recorder" in self.hass.config.components and not runtime.bootstrapped:
                    runtime.bootstrapped = True
                    self._mark_changed()
                await self._async_snapshot_dirty([person_id])
            if changed is not None:  # the score window, replayed outside the locks
                try:
                    await self._async_rescore(runtime, full=changed > 0)
                except Exception as err:  # noqa: BLE001
                    _LOGGER.warning(
                        "Replay of the scores of %s failed (%r): kept as stored", person_id, err
                    )
        if self._unloading:
            return
        self._schedule_save()
        await self.async_refresh()  # not debounced: publish the merged history now

    async def async_exclude(
        self, person_ids: list[str], start: datetime, end: datetime, include: bool = False
    ) -> dict[str, int]:
        """``exclude_absences`` / ``include_absences``: per person, how many closed
        absences departing in ``[start, end)`` changed (spec §4.5).

        The models drop (or take back) their records and maturity window
        (``PersonModel.exclude``/``include``; an excluded window is refilled by a
        replay outside the locks). The co-arrival counts change by the difference
        between the stored absences counted before and after (the warm-up rule), so
        an ``include`` of the same range takes back exactly what ``exclude`` took.
        """
        changed: dict[str, int] = {}
        async with self._lock:
            co_rows = await self._async_co_rows_all()
            for person_id in person_ids:
                runtime = self.persons[person_id]
                func = runtime.model.include if include else runtime.model.exclude
                changed[person_id] = await self._async_model_job(runtime, func, start, end)
                if changed[person_id] and co_rows is not None:
                    # one person at a time: the shift is that person's (``async_reset``)
                    co_after = await self._async_co_rows_all()
                    if co_after is not None:
                        await self._async_shift_co_arrival(person_id, co_rows, co_after)
                    co_rows = co_after
            if any(changed.values()):
                self._mark_changed()
                await self._async_snapshot_dirty([p for p, n in changed.items() if n])
        for person_id, n in changed.items():
            runtime = self.persons[person_id]
            # also after an include: records not set aside (a 0.7.0 save) are replayed
            if n and runtime.model.needs_rescore():
                try:
                    await self._async_rescore(runtime)
                except Exception as err:  # noqa: BLE001
                    _LOGGER.warning(
                        "Replay of the scores of %s failed (%r): kept as stored", person_id, err
                    )
        self._schedule_save()
        await self.async_refresh()
        return changed

    async def _async_co_rows_all(self) -> dict[str, list[Row]] | None:
        """Every stored absence per person (None while the warm-up is owed)."""
        if self._co_warm_owed or self._co.until is None:
            return None
        rows: dict[str, list[Row]] = {}
        for pid, runtime in self.persons.items():
            rows[pid], _unclosed = await self._async_model_job(
                runtime, _co_rows, runtime.model, float("-inf")
            )
        return rows

    async def _async_shift_co_arrival(
        self, person_id: str, before: dict[str, list[Row]], after: dict[str, list[Row]]
    ) -> None:
        """Shift the co-arrival counts by what the stored absences count after minus
        before (both up to the counted horizon; under ``self._lock``). The shift is
        kept apart (``_co_shift``), so the live counts are never clamped by it."""
        until = datetime.fromtimestamp(self._co.until or 0.0, dt_util.UTC)
        old, new = await self.hass.async_add_executor_job(
            lambda: (
                co_arrival_from_episodes(before, until),
                co_arrival_from_episodes(after, until),
            )
        )
        dj, dn = new.joint - old.joint, new.total - old.total
        if dj or dn:
            j, n = self._co_shift.get(person_id, (0, 0))
            self._co_shift[person_id] = (j + dj, n + dn)
            self._mark_changed()

    async def async_episode_counts(self, person_id: str) -> dict[str, int]:
        """Stored episodes by kind (model call under the person lock)."""
        runtime = self.persons[person_id]
        return await self._async_model_job(runtime, runtime.model.episode_counts)

    async def async_timing_calibration(self, person_id: str) -> dict[str, Any]:
        """The person's timing calibration state (diagnostics; under the person lock)."""
        runtime = self.persons[person_id]
        return await self._async_model_job(runtime, runtime.model.calibration_state)

    async def async_model_diagnostics(self, person_id: str) -> dict[str, Any]:
        """The person's reliability table, day types and set-aside records
        (``PersonModel.diagnostics``; under the person lock)."""
        runtime = self.persons[person_id]
        return await self._async_model_job(runtime, runtime.model.diagnostics)

    @property
    def quarantined(self) -> list[str]:
        """Persons with an unreadable stored block kept aside (``quarantine``)."""
        return sorted(self._quarantine)

    def co_arrival_shift(self, person_id: str) -> tuple[int, int]:
        """(joint, total) the person's exclusions took from the co-arrival counts."""
        return self._co_shift.get(person_id, (0, 0))

    async def async_score_records(self, person_id: str) -> list[Any]:
        """Score records of the maturity window, oldest first (under the person lock)."""
        runtime = self.persons[person_id]
        return await self._async_model_job(runtime, runtime.model.records)


def _load_model(pdata: dict[str, Any], config: ModelConfig) -> PersonModel:
    """``PersonModel`` of a stored v3 person (executor).

    Records missing from the maturity window or stale (after the migration, a horizon
    change, a new habit version) are replayed after the setup, in the background
    (``HRPCoordinator._async_rescore_stored``).
    """
    if "episodes" not in pdata:
        return PersonModel(config)
    return PersonModel.from_dict(pdata, config)


def _warm_co_arrival(columns: dict[str, Any], until: float) -> CoArrivalLearner:
    """Co-arrival counts of the stored absences up to ``until`` (executor, no lock:
    the columns of a snapshot are never mutated)."""
    learner = CoArrivalLearner()
    learner.advance({pid: episodes_of_columns(cols) for pid, cols in columns.items()}, until)
    return learner


def _warm_horizon(
    snapshots: dict[str, dict[str, Any]], taken: dict[str, float | None], now: float
) -> float:
    """The first arrivals the snapshots settle (``house.settled_until``): each person's
    absence not closed yet, else the time of the snapshot (or, unknown, the newest
    stored return); the live counting takes over from there."""
    known: list[float | None] = []
    for pid, snap in snapshots.items():
        absence = snap.get("absence") if isinstance(snap.get("absence"), dict) else {}
        arrival = absence.get("arrival")
        if absence.get("is_home") is False and isinstance(absence.get("since"), int | float):
            known.append(float(absence["since"]))
        elif (
            isinstance(arrival, list) and len(arrival) == 3 and isinstance(arrival[1], int | float)
        ):
            known.append(float(arrival[1]))
        elif taken.get(pid) is not None:
            known.append(taken[pid])
        else:
            backs = [b for _l, b, _k in episodes_of_columns(snap.get("episodes"))]
            known.append(max(backs) if backs else None)
    return settled_until(now, known)


def _co_rows(model: PersonModel, since: float) -> tuple[list[Row], float | None]:
    """The closed absences ending after ``since`` and the start of the absence not
    closed yet (executor, under the person lock)."""
    rows = [
        (e.left_at.timestamp(), e.returned_at.timestamp(), e.kind)
        for e in model.store.all()
        if e.returned_at.timestamp() > since
    ]
    unclosed = model.unclosed_since
    return rows, unclosed.timestamp() if unclosed is not None else None


def _take_snapshot(runtime: PersonRuntime) -> None:
    """Snapshot the model's JSON blocks (executor, under runtime.lock)."""
    model = runtime.model
    runtime.snapshot = model.to_dict()
    runtime.snapshot_at = dt_util.utcnow().timestamp()
    runtime.snapshot_version = model.version
    runtime.snapshot_buffer = model.buffer_version

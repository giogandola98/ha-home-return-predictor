"""Runtime behaviour: executor/locks, listeners, return event, saves, aggregation, bootstrap."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import threading
from collections.abc import Generator
from datetime import date, datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers.update_coordinator import UpdateFailed
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_capture_events,
    async_fire_time_changed,
)

from custom_components.home_return_predictor.const import (
    DOMAIN,
    EVENT_RETURN_DETECTED,
    SAVE_DELAY_SECONDS,
)
from custom_components.home_return_predictor.coordinator import (
    HRPCoordinator,
    _Computed,
    build_reason,
)
from custom_components.home_return_predictor.history import (
    HomeZone,
    _event_dates,
    _load_history_chunked,
    states_to_history,
)
from custom_components.home_return_predictor.hrp_core import PersonModel
from custom_components.home_return_predictor.hrp_core.base import (
    ModelConfig,
    Prediction,
    PresenceTransition,
)
from custom_components.home_return_predictor.hrp_core.survival import (
    GRID,
    ArrivalDistribution,
)

from .conftest import ALICE, BOB, HOME_LAT, HOME_LON, person_attrs

COORD = "custom_components.home_return_predictor.coordinator"
WORK = HomeZone("zone.work", "Work", HOME_LAT, HOME_LON, 200)


def _offset(meters_north: float) -> float:
    return HOME_LAT + meters_north / 111_195


def _forced_distribution(p: float, eta: timedelta | None, horizon: float) -> Any:
    """A served distribution with ``F(horizon) == p``: mass ``p`` at the ETA (at the
    horizon when the ETA is later or unknown), the rest after two days."""
    at = min(eta.total_seconds() / 60.0, horizon) if eta is not None else horizon
    values = tuple(0.0 if x < at else (p if x < 2 * 1440 else 1.0) for x in GRID)
    return ArrivalDistribution(values)


@pytest.fixture
def forced() -> Generator[dict[str, tuple[float, timedelta | None]]]:
    """Force (probability, eta offset) per person on top of the real model output.

    0.7.0: the house reads the served distributions (A16), so the forced prediction
    carries one whose value at the horizon is the forced probability.
    """
    values: dict[str, tuple[float, timedelta | None]] = {}
    original = HRPCoordinator._compute

    def _compute(self: HRPCoordinator, runtime: Any, model_input: Any) -> _Computed:
        computed = original(self, runtime, model_input)
        if computed.prediction is not None and runtime.entity_id in values:
            p, eta = values[runtime.entity_id]
            dist = None
            if computed.arrival is not None:
                dist = _forced_distribution(p, eta, self.model_config.horizon_minutes)
                computed.arrival = dist
            computed.prediction = dataclasses.replace(
                computed.prediction,
                probability=p,
                eta=model_input.now + eta if eta is not None else None,
                distribution=dist,
            )
        return computed

    with patch.object(HRPCoordinator, "_compute", _compute):
        yield values


async def _leave(hass: HomeAssistant, person: str, name: str, meters: float = 5_000) -> None:
    hass.states.async_set(person, "not_home", person_attrs(name, _offset(meters), HOME_LON))
    await hass.async_block_till_done()


# --------------------------------------------------------------------------- H1


async def test_model_calls_run_in_executor(
    hass: HomeAssistant, setup_home: None, config_entry: MockConfigEntry
) -> None:
    """Live observe_transition runs in a worker thread, not in the event loop."""
    threads: list[bool] = []
    original = PersonModel.observe_transition

    def _observe(self: PersonModel, *args: Any, **kwargs: Any) -> Any:
        threads.append(threading.current_thread() is threading.main_thread())
        return original(self, *args, **kwargs)

    with patch.object(PersonModel, "observe_transition", _observe):
        assert await hass.config_entries.async_setup(config_entry.entry_id)
        await hass.async_block_till_done()
        coordinator = config_entry.runtime_data
        await _leave(hass, ALICE, "Alice")
        await hass.async_block_till_done()
    assert coordinator.persons[ALICE].is_home is False
    assert threads and not any(threads)


async def test_setup_catch_up_observed_in_executor(
    hass: HomeAssistant,
    setup_home: None,
    config_entry: MockConfigEntry,
    hass_storage: dict[str, Any],
) -> None:
    """A departure missed while stopped is fed to the model from a worker thread."""
    hass_storage[f"{DOMAIN}.{config_entry.entry_id}"] = {
        "version": 1,
        "minor_version": 1,
        "key": f"{DOMAIN}.{config_entry.entry_id}",
        "data": {"schema": 1, "persons": {ALICE: {"model": {}, "is_home": True}}},
    }
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(5_000)))
    calls: list[bool] = []
    original = PersonModel.observe_transition

    def _observe(self: PersonModel, *args: Any, **kwargs: Any) -> Any:
        calls.append(threading.current_thread() is threading.main_thread())
        return original(self, *args, **kwargs)

    with patch.object(PersonModel, "observe_transition", _observe):
        assert await hass.config_entries.async_setup(config_entry.entry_id)
        await hass.async_block_till_done()
    assert calls == [False]


# --------------------------------------------------------------------------- H2


async def test_failed_first_refresh_does_not_leak_listeners(
    hass: HomeAssistant, setup_home: None, config_entry: MockConfigEntry
) -> None:
    """A failed first refresh unsubscribes; the retry subscribes exactly once."""
    created: list[HRPCoordinator] = []

    async def _fail(self: HRPCoordinator) -> Any:
        created.append(self)
        raise UpdateFailed("boom")

    with patch.object(HRPCoordinator, "_async_update_data", _fail):
        assert not await hass.config_entries.async_setup(config_entry.entry_id)
        await hass.async_block_till_done()
    assert config_entry.state is ConfigEntryState.SETUP_RETRY
    failed = created[0]
    assert failed._unsub_tracking is None
    assert failed._unsub_stop is None

    await hass.config_entries.async_reload(config_entry.entry_id)
    await hass.async_block_till_done()
    assert config_entry.state is ConfigEntryState.LOADED
    live = config_entry.runtime_data
    assert live is not failed
    await _leave(hass, ALICE, "Alice")
    # Only the live coordinator tracks the departure (the failed one is unsubscribed).
    assert live.persons[ALICE].is_home is False
    assert failed.persons[ALICE].is_home is True


# --------------------------------------------------------------------------- H3


async def test_return_event_once_per_absence_with_hysteresis(
    hass: HomeAssistant,
    loaded_entry: MockConfigEntry,
    freezer: FrozenDateTimeFactory,
    forced: dict[str, tuple[float, timedelta | None]],
) -> None:
    """One event per absence; returning turns off only below threshold - 0.05."""
    coordinator = loaded_entry.runtime_data
    events = async_capture_events(hass, EVENT_RETURN_DETECTED)
    freezer.tick(timedelta(minutes=1))
    await _leave(hass, BOB, "Bob")

    async def _refresh(p: float) -> str:
        forced[BOB] = (p, timedelta(minutes=20))
        await coordinator.async_refresh()
        await hass.async_block_till_done()
        return hass.states.get("binary_sensor.bob_returning").state

    assert await _refresh(0.5) == "off"
    assert await _refresh(0.65) == "on"
    assert len(events) == 1
    assert await _refresh(0.57) == "on"  # within hysteresis (0.6 - 0.05)
    assert await _refresh(0.54) == "off"
    assert await _refresh(0.7) == "on"
    assert len(events) == 1  # same absence: no second event
    runtime = coordinator.persons[BOB]
    assert runtime.event_left_at == runtime.left_at

    # New absence -> new event.
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=5))
    await _leave(hass, BOB, "Bob")
    assert await _refresh(0.7) == "on"
    assert len(events) == 2


async def test_return_event_rearms_after_30_minutes_below(
    hass: HomeAssistant,
    loaded_entry: MockConfigEntry,
    freezer: FrozenDateTimeFactory,
    forced: dict[str, tuple[float, timedelta | None]],
) -> None:
    """An early false alarm does not swallow the event of the real return."""
    coordinator = loaded_entry.runtime_data
    events = async_capture_events(hass, EVENT_RETURN_DETECTED)
    freezer.tick(timedelta(minutes=1))
    await _leave(hass, BOB, "Bob")

    async def _refresh(p: float, minutes: float = 2) -> str:
        freezer.tick(timedelta(minutes=minutes))
        forced[BOB] = (p, timedelta(minutes=20))
        await coordinator.async_refresh()
        await hass.async_block_till_done()
        return hass.states.get("binary_sensor.bob_returning").state

    assert await _refresh(0.7) == "on"  # false alarm
    assert len(events) == 1
    assert await _refresh(0.2) == "off"
    assert await _refresh(0.2, 20) == "off"  # 22 min below
    assert await _refresh(0.7) == "on"
    assert len(events) == 1  # not re-armed yet
    assert await _refresh(0.2) == "off"
    assert await _refresh(0.2, 31) == "off"  # 31 min below
    assert await _refresh(0.7) == "on"
    assert len(events) == 2  # the real return
    assert await _refresh(0.7) == "on"
    assert len(events) == 2  # rising edge only


async def test_return_event_not_refired_after_restart(
    hass: HomeAssistant,
    loaded_entry: MockConfigEntry,
    freezer: FrozenDateTimeFactory,
    forced: dict[str, tuple[float, timedelta | None]],
    hass_storage: dict[str, Any],
) -> None:
    """event_left_at is persisted: a reload during the same absence does not re-fire."""
    coordinator = loaded_entry.runtime_data
    events = async_capture_events(hass, EVENT_RETURN_DETECTED)
    freezer.tick(timedelta(minutes=1))
    await _leave(hass, BOB, "Bob")
    forced[BOB] = (0.9, timedelta(minutes=10))
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert len(events) == 1
    left_at = coordinator.persons[BOB].left_at

    assert await hass.config_entries.async_reload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    stored = hass_storage[f"{DOMAIN}.{loaded_entry.entry_id}"]["data"]["persons"][BOB]
    assert stored["presence"]["event_left_at"] == left_at.timestamp()
    coordinator = loaded_entry.runtime_data
    assert coordinator.persons[BOB].event_left_at == left_at
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert hass.states.get("binary_sensor.bob_returning").state == "on"
    assert len(events) == 1


# --------------------------------------------------------------------------- H4


async def test_save_only_when_changed(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Unchanged updates schedule no save; a change schedules one with the long delay."""
    coordinator = loaded_entry.runtime_data
    # the first-start background jobs (bootstrap, co-arrival warm-up) save once when
    # they finish: wait for them, or a loaded runner lets them land inside the patch
    await coordinator.async_wait_rescore()
    assert SAVE_DELAY_SECONDS == 600
    with patch.object(coordinator.storage._store, "async_delay_save") as delay_save:
        await coordinator.async_refresh()
        await coordinator.async_refresh()
        await coordinator.async_refresh()
        assert delay_save.call_count == 0
        await coordinator.async_set_mode(ALICE, "live")
        assert delay_save.call_count == 1
        assert delay_save.call_args.args[1] == SAVE_DELAY_SECONDS
        await coordinator.async_refresh()
        assert delay_save.call_count == 1


async def test_final_write_on_stop(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, hass_storage: dict[str, Any]
) -> None:
    """A pending delayed save is written on Home Assistant's final write."""
    coordinator = loaded_entry.runtime_data
    key = f"{DOMAIN}.{loaded_entry.entry_id}"
    hass_storage.pop(key, None)
    await coordinator.async_set_mode(ALICE, "live")
    assert key not in hass_storage  # delayed
    await hass.async_stop(force=True)
    assert hass_storage[key]["data"]["persons"][ALICE]["mode"] == "live"


async def test_unload_awaits_pending_observation(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, hass_storage: dict[str, Any]
) -> None:
    """Observations in flight at unload finish before the final save; nothing runs after."""
    coordinator = loaded_entry.runtime_data
    key = f"{DOMAIN}.{loaded_entry.entry_id}"
    started = threading.Event()
    release = threading.Event()
    original = PersonModel.observe_transition

    def _observe(self: PersonModel, *args: Any, **kwargs: Any) -> Any:
        started.set()
        release.wait(5)
        return original(self, *args, **kwargs)

    with patch.object(PersonModel, "observe_transition", _observe):
        # No coordinates: no fix-triggered refresh, only the observation.
        hass.states.async_set(ALICE, "not_home", {"friendly_name": "Alice"})
        for _ in range(200):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert coordinator._observe_tasks
        unload = hass.async_create_task(hass.config_entries.async_unload(loaded_entry.entry_id))
        await asyncio.sleep(0.05)
        assert not unload.done()
        with (
            patch.object(coordinator, "_async_update_data") as update,
            patch.object(coordinator.storage, "async_schedule_save") as schedule_save,
        ):
            release.set()
            assert await asyncio.wait_for(unload, 5)
            assert not coordinator._observe_tasks
            async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=30))
            await hass.async_block_till_done()
        update.assert_not_called()  # no refresh (and no later save) after the final save
        schedule_save.assert_not_called()
    person = hass_storage[key]["data"]["persons"][ALICE]
    assert "legacy" not in person
    assert person["absence"]["is_home"] is False and person["absence"]["since"] is not None


# --------------------------------------------------------------------------- H5 / H6


async def test_house_eta_from_medium_probability(
    hass: HomeAssistant,
    loaded_entry: MockConfigEntry,
    freezer: FrozenDateTimeFactory,
    forced: dict[str, tuple[float, timedelta | None]],
) -> None:
    """House ETA with a medium house probability, even when nobody is 'returning'.

    0.7.0: the house ETA is the median of the house distribution (gate: its F(H) >=
    0.25), ``eta_person`` the person most likely home by then; the candidates stay
    per person."""
    coordinator = loaded_entry.runtime_data
    freezer.tick(timedelta(minutes=1))
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    forced[ALICE] = (0.45, timedelta(minutes=30))
    forced[BOB] = (0.2, timedelta(minutes=10))  # earlier but below 0.25
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert hass.states.get("binary_sensor.house_someone_returning").state == "off"
    eta_state = hass.states.get("sensor.house_next_return_eta")
    house = coordinator.data.house
    median = house.arrival.quantile(0.5)
    expected = house.arrival_now + timedelta(minutes=median)
    assert 10 < median <= 30  # Bob's 20 % at 10 min is not enough for a median
    assert house.next_eta == expected
    assert dt_util.parse_datetime(eta_state.state) == expected.replace(microsecond=0)
    assert eta_state.attributes["eta_person"] == ALICE
    expected = coordinator.data.persons[ALICE].prediction.eta
    # Per-person candidates (probability in %), Bob excluded (< 25 %).
    candidates = [
        {"person": ALICE, "probability": 45.0, "eta": expected.isoformat(), "advisory": True}
    ]
    assert eta_state.attributes["candidates"] == candidates
    prob_attrs = hass.states.get("sensor.house_return_probability").attributes
    assert prob_attrs["candidates"] == candidates
    forced[BOB] = (0.8, timedelta(hours=3))
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    persons = [
        c["person"]
        for c in hass.states.get("sensor.house_next_return_eta").attributes["candidates"]
    ]
    assert persons == [ALICE, BOB]  # sorted by ETA
    assert coordinator.data.house.eta_person == ALICE
    # Person ETA is published whenever away, even at low probability.
    assert hass.states.get("sensor.bob_return_eta").state not in ("unknown", "unavailable")
    assert hass.states.get("binary_sensor.alice_returning").state == "off"


async def test_unknown_person_excluded(
    hass: HomeAssistant,
    setup_home: None,
    config_entry: MockConfigEntry,
) -> None:
    """A person never seen with a known state is neither home nor away."""
    hass.states.async_set(BOB, "unknown", {"friendly_name": "Bob"})
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(5_000)))
    with patch.object(PersonModel, "observe_gps", autospec=True) as log:
        log.return_value = False
        assert await hass.config_entries.async_setup(config_entry.entry_id)
        await hass.async_block_till_done()
        coordinator = config_entry.runtime_data
        assert all(call.args[0] is coordinator.persons[ALICE].model for call in log.call_args_list)
    result = coordinator.data.persons[BOB]
    assert result.prediction is None and result.state_unknown
    house = coordinator.data.house
    assert house.persons_unknown == [BOB]
    assert house.persons_home == []
    assert house.probability == pytest.approx(
        coordinator.data.persons[ALICE].prediction.probability
    )
    assert hass.states.get("sensor.bob_return_probability").state == "unknown"
    assert hass.states.get("sensor.bob_return_probability").attributes["state_unknown"] is True
    assert hass.states.get("binary_sensor.bob_returning").attributes["state_unknown"] is True
    assert hass.states.get("sensor.house_return_probability").attributes["persons_unknown"] == [BOB]


# --------------------------------------------------------------------------- H7


def _st(
    state: str, ts: datetime, lat: float | None = None, changed: datetime | None = None
) -> State:
    attrs = {"latitude": lat, "longitude": HOME_LON, "gps_accuracy": 10} if lat else {}
    return State(ALICE, state, attrs, last_updated=ts, last_changed=changed or ts)


def test_history_uses_last_changed_and_downsamples() -> None:
    """Transitions use last_changed; fixes are kept at most one per minute."""
    t0 = dt_util.utcnow() - timedelta(hours=5)
    states = [
        # include_start_time_state row: last_updated rewritten, last_changed exact
        _st("home", t0 + timedelta(minutes=1), HOME_LAT, changed=t0),
        _st("not_home", t0 + timedelta(minutes=10), _offset(1000)),
        *[
            _st(
                "not_home",
                t0 + timedelta(minutes=10, seconds=10 * i),
                _offset(1000 + i * 10),
                changed=t0 + timedelta(minutes=10),
            )
            for i in range(1, 13)
        ],
    ]
    transitions, fixes = states_to_history(states, "zone.home", WORK)
    assert transitions[0] == PresenceTransition(ts=t0, is_home=True)
    assert transitions[1].ts == t0 + timedelta(minutes=10)
    # 13 rows over 2 minutes past the first fix -> 1 + 2 fixes (+ the home fix)
    gaps = [(b.ts - a.ts).total_seconds() for a, b in zip(fixes, fixes[1:], strict=False)]
    assert all(g >= 60 for g in gaps)
    assert len(fixes) == 4


def test_history_custom_zone_inaccurate_fix_is_no_information() -> None:
    """In a non-default zone an inaccurate fix does not create a departure."""
    t0 = dt_util.utcnow() - timedelta(hours=5)
    inside = {"latitude": HOME_LAT, "longitude": HOME_LON, "gps_accuracy": 10}
    blurry = {"latitude": _offset(5000), "longitude": HOME_LON, "gps_accuracy": 900}
    states = [
        State(ALICE, "not_home", inside, last_updated=t0, last_changed=t0),
        State(ALICE, "not_home", blurry, last_updated=t0 + timedelta(minutes=5), last_changed=t0),
    ]
    transitions, _ = states_to_history(states, "zone.work", WORK)
    assert [t.is_home for t in transitions] == [True]


def test_history_chunked_queries(hass: HomeAssistant) -> None:
    """The recorder is queried in 7-day windows and chunks are reduced incrementally."""
    end = dt_util.utcnow()
    start = end - timedelta(days=20)
    windows: list[tuple[datetime, datetime]] = []

    def _fetch(_hass: Any, _entity: str, s: datetime, e: datetime) -> list[State]:
        windows.append((s, e))
        return [_st("not_home" if len(windows) % 2 else "home", s + timedelta(hours=1))]

    with patch("custom_components.home_return_predictor.history._fetch_states", _fetch):
        transitions, _ = _load_history_chunked(hass, ALICE, "zone.home", WORK, start, end)
    assert len(windows) == 3
    assert all(e - s <= timedelta(days=7) for s, e in windows)
    assert windows[0][0] == start and windows[-1][1] == end
    assert [t.is_home for t in transitions] == [False, True, False]


def test_history_chunk_start_state_gives_no_fix(hass: HomeAssistant) -> None:
    """The synthetic start-time state of each chunk (timestamps = chunk start) is no fix.

    Mirrors the recorder: with include_start_time_state the first row of a window
    carries last_updated_ts = last_changed_ts = 0, which LazyState replaces with the
    window start, while the attributes are those of the last real (older) state.
    """
    end = dt_util.utcnow()
    start = end - timedelta(days=10)  # two chunks
    away = _offset(5_000)
    windows: list[datetime] = []

    def _fetch(_hass: Any, _entity: str, s: datetime, e: datetime) -> list[State]:
        windows.append(s)
        if len(windows) == 1:
            return [
                _st("home", s, HOME_LAT),  # synthetic
                _st("not_home", s + timedelta(days=1), away),  # real departure
            ]
        return [_st("not_home", s, away)]  # synthetic only: no row in this window

    with patch("custom_components.home_return_predictor.history._fetch_states", _fetch):
        transitions, fixes = _load_history_chunked(hass, ALICE, "zone.home", WORK, start, end)
    assert len(windows) == 2
    assert [t.is_home for t in transitions] == [True, False]
    assert [f.ts for f in fixes] == [start + timedelta(days=1)]  # no fix at chunk starts


def test_holiday_multi_day_expansion() -> None:
    """All-day multi-day events cover every date (end exclusive)."""
    assert _event_dates({"start": "2026-08-10", "end": "2026-08-13"}) == [
        date(2026, 8, 10),
        date(2026, 8, 11),
        date(2026, 8, 12),
    ]
    assert _event_dates({"start": "2026-08-10", "end": "2026-08-11"}) == [date(2026, 8, 10)]
    tz = dt_util.get_default_time_zone()
    start = datetime(2026, 8, 10, 9, tzinfo=tz).isoformat()
    end = datetime(2026, 8, 11, 18, tzinfo=tz).isoformat()
    assert _event_dates({"start": start, "end": end}) == [date(2026, 8, 10), date(2026, 8, 11)]
    assert _event_dates({"start": "garbage"}) == []


# --------------------------------------------------------------------------- H8


async def test_bootstrap_left_at_from_history(
    hass: HomeAssistant, setup_home: None, config_entry: MockConfigEntry
) -> None:
    """Without stored data, an earlier departure from history replaces boot last_changed."""
    departed = dt_util.utcnow() - timedelta(hours=3)
    history = (
        [
            PresenceTransition(ts=departed - timedelta(hours=10), is_home=True),
            PresenceTransition(ts=departed, is_home=False),
        ],
        [],
    )
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(5_000)))
    with patch(f"{COORD}.async_load_person_history", return_value=history):
        assert await hass.config_entries.async_setup(config_entry.entry_id)
        await config_entry.runtime_data.async_wait_rescore()  # the bootstrap retrain
        await hass.async_block_till_done()
    runtime = config_entry.runtime_data.persons[ALICE]
    assert runtime.left_at == departed


# --------------------------------------------------------------------------- H9


def test_build_reason_uses_shift_label() -> None:
    """The reason text shows the model's shift label."""
    left = dt_util.utcnow() - timedelta(hours=2)
    prediction = Prediction(
        probability=0.4,
        prior_probability=0.3,
        likelihood_ratio=1.2,
        eta=None,
        eta_habit=None,
        eta_position=None,
        approach_speed_kmh=None,
        approach_class=None,
        distance_m=None,
        is_home=False,
        reason={"shift_label": "morning"},
    )
    assert "(morning)" in build_reason(prediction, left)


# --------------------------------------------------------------------------- per-person isolation


async def test_one_person_error_does_not_hide_the_others(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """A failing model only makes that person's entities unavailable."""
    coordinator = loaded_entry.runtime_data
    original = HRPCoordinator._compute

    def _compute(self: HRPCoordinator, runtime: Any, model_input: Any) -> Any:
        if runtime.entity_id == BOB:
            raise ValueError("corrupt model")
        return original(self, runtime, model_input)

    with patch.object(HRPCoordinator, "_compute", _compute):
        await coordinator.async_refresh()
        await hass.async_block_till_done()
        assert coordinator.last_update_success
        assert BOB not in coordinator.data.persons
        assert ALICE in coordinator.data.persons
        assert BOB in coordinator.data.house.persons_unknown
        assert hass.states.get("sensor.bob_return_probability").state == "unavailable"
        assert hass.states.get("sensor.alice_return_probability").state != "unavailable"

    def _all_fail(self: HRPCoordinator, runtime: Any, model_input: Any) -> Any:
        raise ValueError("corrupt model")

    with patch.object(HRPCoordinator, "_compute", _all_fail):
        await coordinator.async_refresh()
        await hass.async_block_till_done()
        assert not coordinator.last_update_success


# --------------------------------------------------------------------------- learning consistency


async def test_home_blip_continues_absence(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """Leaving again within MIN_HOME_STAY_MINUTES keeps the original departure time."""
    coordinator = loaded_entry.runtime_data
    freezer.tick(timedelta(minutes=1))
    await _leave(hass, ALICE, "Alice")
    left_at = coordinator.persons[ALICE].left_at
    freezer.tick(timedelta(hours=3))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=2))
    await _leave(hass, ALICE, "Alice")
    runtime = coordinator.persons[ALICE]
    assert runtime.left_at == left_at
    assert (await coordinator.async_episode_counts(ALICE))["e"] == 0
    await coordinator.async_refresh()
    reason = coordinator.data.persons[ALICE].prediction.reason
    assert reason["minutes_away"] == pytest.approx(182, abs=1)


async def test_house_advisory_when_a_contributor_is_learning(
    hass: HomeAssistant,
    loaded_entry: MockConfigEntry,
    freezer: FrozenDateTimeFactory,
    forced: dict[str, tuple[float, timedelta | None]],
) -> None:
    """House numbers taken from a learning model are advisory, even if someone is live."""
    coordinator = loaded_entry.runtime_data
    await hass.services.async_call(
        "select",
        "select_option",
        {"entity_id": "select.alice_mode", "option": "live"},
        blocking=True,
    )
    freezer.tick(timedelta(minutes=1))
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    forced[ALICE] = (0.3, timedelta(minutes=40))
    forced[BOB] = (0.5, timedelta(minutes=20))  # learning model drives the house ETA
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    house = coordinator.data.house
    assert coordinator.data.persons[ALICE].effective_mode == "live"
    assert coordinator.data.persons[BOB].effective_mode == "learning"
    assert house.eta_person == BOB and house.advisory is True
    attrs = hass.states.get("sensor.house_next_return_eta").attributes
    assert attrs["advisory"] is True
    assert {c["person"]: c["advisory"] for c in attrs["candidates"]} == {
        ALICE: False,
        BOB: True,
    }
    # Only the live person away: the house numbers are live.
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    assert coordinator.data.house.advisory is False


async def test_removed_person_keeps_stored_model(
    hass: HomeAssistant,
    loaded_entry: MockConfigEntry,
    hass_storage: dict[str, Any],
) -> None:
    """Data of a person no longer configured survives saves (re-adding restores it)."""
    key = f"{DOMAIN}.{loaded_entry.entry_id}"
    assert await hass.config_entries.async_unload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    carol = {
        "mode": "live",
        "presence": {"is_home": True, "left_at": None, "event_left_at": None},
        "bootstrapped": True,
        "episodes": {
            "v": 1,
            "l": [1_800_000_000],
            "r": [1_800_003_600],
            "k": "e",
            "dt": "w",
            "src": "m",
        },
    }
    hass_storage[key]["data"]["persons"]["person.carol"] = carol
    assert await hass.config_entries.async_setup(loaded_entry.entry_id)
    await hass.async_block_till_done()
    assert "person.carol" not in loaded_entry.runtime_data.persons
    assert await hass.config_entries.async_unload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    persons = hass_storage[key]["data"]["persons"]
    assert persons["person.carol"] == carol
    assert set(persons) == {ALICE, BOB, "person.carol"}


async def test_horizon_change_keeps_scored_absences(
    hass: HomeAssistant,
    setup_home: None,
    config_entry: MockConfigEntry,
    hass_storage: dict[str, Any],
) -> None:
    """Scores learnt with another horizon are replayed for the configured one, not reset."""
    model = PersonModel(ModelConfig(horizon_minutes=60.0, timezone=dt_util.get_default_time_zone()))
    now = dt_util.utcnow()
    transitions = []
    for day in range(40, 0, -1):
        left = now - timedelta(days=day, hours=2)
        transitions += [
            PresenceTransition(left, False),
            PresenceTransition(left + timedelta(hours=8), True),
        ]
    model.load_history(transitions)
    assert model.to_dict()["scores"]["h"] == 60.0 and model.records()
    block = {
        "mode": "auto",
        "presence": {"is_home": True, "left_at": None, "event_left_at": None},
        "bootstrapped": True,
        **model.to_dict(),
    }
    key = f"{DOMAIN}.{config_entry.entry_id}"
    hass_storage[key] = {
        "version": 2,
        "minor_version": 1,
        "key": key,
        "data": {"schema": 3, "persons": {ALICE: block}},
    }
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await config_entry.runtime_data.async_wait_rescore()  # replay after setup, refreshed
    await hass.async_block_till_done()
    runtime = config_entry.runtime_data.persons[ALICE]
    assert runtime.snapshot["scores"]["h"] == 90.0
    assert runtime.snapshot["scores"]["i"]
    attrs = hass.states.get("sensor.alice_model_maturity").attributes
    assert attrs["scored_absences"] > 0
    assert await hass.config_entries.async_unload(config_entry.entry_id)
    await hass.async_block_till_done()
    assert hass_storage[key]["data"]["persons"][ALICE]["scores"]["h"] == 90.0


async def test_restart_mid_absence_gives_one_episode_with_landmarks_of_both_halves(
    hass: HomeAssistant,
    setup_home: None,
    config_entry: MockConfigEntry,
    freezer: FrozenDateTimeFactory,
) -> None:
    """Unload and set up again between departure and arrival: one episode, one record
    whose served bytes hold the landmarks sampled before and after the restart."""
    from custom_components.home_return_predictor.hrp_core.model import MISSING

    async def _minutes(n: int) -> None:
        # Explicit refreshes: the timer-driven cadence of the test harness jitters.
        for _ in range(n // 2):
            freezer.tick(timedelta(minutes=2))
            async_fire_time_changed(hass, dt_util.utcnow())
            await hass.async_block_till_done()
            await config_entry.runtime_data.async_refresh()

    freezer.move_to("2026-03-02 08:00:00+00:00")
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    await _leave(hass, ALICE, "Alice")
    left = config_entry.runtime_data.persons[ALICE].model.away_since
    await _minutes(62)  # landmarks 1-6
    before = config_entry.runtime_data.persons[ALICE].model.open_buffer()
    assert len(before) == 6 and MISSING not in before
    assert await hass.config_entries.async_unload(config_entry.entry_id)
    await hass.async_block_till_done()

    freezer.tick(timedelta(minutes=30))  # HA down: landmarks 7 and 8 are never sampled
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    model = config_entry.runtime_data.persons[ALICE].model
    assert model.away_since == left  # the same absence goes on
    assert model.open_buffer()[: len(before)] == before  # restored from the store
    await _minutes(60)
    after = model.open_buffer()
    assert after[: len(before)] == before
    gap = [i for i, b in enumerate(after) if b == MISSING]
    assert gap == [6, 7] and len(after) == 15  # landmarks 7-8 missed while down

    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    await _minutes(10)  # the stay is confirmed: the absence closes
    await config_entry.runtime_data.async_refresh()
    assert model.episode_counts() == {"e": 1, "t": 0, "x": 0}
    episode = model.store.all()[0]
    assert episode.left_at == left and episode.source == "l"
    (record,) = model.records()
    assert record.index == int(left.timestamp())
    served = record.served
    assert served is not None and len(served) == record.n >= len(after)
    for i, byte in enumerate(after):
        # live landmarks from both halves; the gap takes the habit replay
        assert served[i] == (record.habit[i] if byte == MISSING else byte)


async def test_cancelled_model_job_keeps_the_lock_until_the_job_finished(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    import asyncio
    import threading

    coordinator = loaded_entry.runtime_data
    runtime = coordinator.persons[ALICE]
    started, release = threading.Event(), threading.Event()

    def job() -> str:
        started.set()
        release.wait(5)
        return "done"

    task = hass.async_create_task(coordinator._async_model_job(runtime, job))
    await hass.async_add_executor_job(started.wait, 5)
    task.cancel()
    await asyncio.sleep(0.05)
    assert runtime.lock.locked()  # the job still runs in its thread
    release.set()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert task.cancelled() and not runtime.lock.locked()


async def test_cancelled_model_job_retrieves_the_job_exception(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, caplog: pytest.LogCaptureFixture
) -> None:
    """Phase 2 follow-up (c): a job failing after its caller was cancelled must not
    leave 'Future exception was never retrieved' behind; it is logged as a warning."""
    import gc

    coordinator = loaded_entry.runtime_data
    runtime = coordinator.persons[ALICE]
    started, release = threading.Event(), threading.Event()
    futures: list[asyncio.Future[Any]] = []
    real_add = hass.async_add_executor_job
    reported: list[str] = []
    loop = asyncio.get_running_loop()
    old_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: reported.append(str(ctx.get("message"))))

    def job() -> None:
        started.set()
        release.wait(5)
        raise RuntimeError("job failed after cancel")

    def add_job(target: Any, *args: Any) -> asyncio.Future[Any]:
        future = real_add(target, *args)
        futures.append(future)
        return future

    try:
        with patch.object(hass, "async_add_executor_job", add_job):
            task = hass.async_create_task(coordinator._async_model_job(runtime, job))
            await asyncio.sleep(0)
        await real_add(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.05)
        release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert task.cancelled() and not runtime.lock.locked()
        assert len(futures) == 1 and futures[0].done()
        futures.clear()
        del task
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(old_handler)
    assert not any("never retrieved" in m for m in reported), reported
    assert "job failed after cancel" in caplog.text
    assert any(r.levelname == "WARNING" and "cancelled" in r.getMessage() for r in caplog.records)

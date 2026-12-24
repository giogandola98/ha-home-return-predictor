"""Entity, mode, prediction, aggregation and event tests."""

from __future__ import annotations

from datetime import timedelta

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_capture_events

from custom_components.homeward.const import (
    CONF_DAY_TYPE_CALENDARS,
    CONF_DAY_TYPE_INVERT,
    CONF_DAY_TYPE_SENSORS,
    CONF_HOLIDAY_CALENDAR,
    CONF_HOME_ZONE,
    CONF_PERSONS,
    CONF_RETURN_THRESHOLD,
    DOMAIN,
    EVENT_RETURN_DETECTED,
    LEGACY_EVENT_RETURN_DETECTED,
)

from .conftest import ALICE, BOB, HOME_LAT, HOME_LON, person_attrs

PERSON_ENTITIES = {
    "binary_sensor.{slug}_returning": "returning",
    "sensor.{slug}_return_probability": "return_probability",
    "sensor.{slug}_return_eta": "return_eta",
    "sensor.{slug}_model_maturity": "model_maturity",
    "sensor.{slug}_return_reason": "return_reason",
    "select.{slug}_mode": "mode",
    "binary_sensor.{slug}_on_trip": "on_trip",
    "sensor.{slug}_arrival": "arrival",
}
HOUSE_ENTITIES = {
    "sensor.house_return_probability": "house_return_probability",
    "sensor.house_next_return_eta": "house_next_return_eta",
    "binary_sensor.house_someone_returning": "house_someone_returning",
    "sensor.house_next_arrival": "house_next_arrival",
    "sensor.house_expected_absence": "house_expected_absence",
    "datetime.house_expected_return": "house_expected_return",
}


async def test_entity_ids(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """All entities exist with stable entity_ids and unique_ids."""
    entry_id = loaded_entry.entry_id
    for slug in ("alice", "bob"):
        for pattern, key in PERSON_ENTITIES.items():
            entity_id = pattern.format(slug=slug)
            entry = entity_registry.async_get(entity_id)
            assert entry is not None, entity_id
            assert entry.unique_id == f"{entry_id}_{slug}_{key}"
            assert hass.states.get(entity_id) is not None
    for entity_id, key in HOUSE_ENTITIES.items():
        entry = entity_registry.async_get(entity_id)
        assert entry is not None, entity_id
        assert entry.unique_id == f"{entry_id}_{key}"

    house = hass.states.get("sensor.house_return_probability")
    assert float(house.state) == 100
    assert house.attributes["occupied"] is True
    assert set(house.attributes["persons_home"]) == {ALICE, BOB}
    assert house.attributes["mode"] == "learning"
    assert house.attributes["advisory"] is True
    assert hass.states.get("binary_sensor.alice_returning").state == "off"
    assert hass.states.get("sensor.alice_return_probability").attributes["mode"] == "learning"


async def test_select_changes_effective_mode(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Forcing live mode changes the effective mode everywhere."""
    assert hass.states.get("select.alice_mode").state == "auto"
    await hass.services.async_call(
        "select",
        "select_option",
        {"entity_id": "select.alice_mode", "option": "live"},
        blocking=True,
    )
    await hass.async_block_till_done()
    assert hass.states.get("select.alice_mode").state == "live"
    returning = hass.states.get("binary_sensor.alice_returning")
    assert returning.attributes["mode"] == "live"
    assert returning.attributes["advisory"] is False
    assert loaded_entry.runtime_data.persons[ALICE].effective_mode == "live"
    house = hass.states.get("sensor.house_return_probability")
    assert house.attributes["mode"] == "live"

    await hass.services.async_call(
        "select",
        "select_option",
        {"entity_id": "select.alice_mode", "option": "auto"},
        blocking=True,
    )
    await hass.async_block_till_done()
    # Fresh model: maturity 0 < threshold - hysteresis -> back to learning.
    assert hass.states.get("binary_sensor.alice_returning").attributes["mode"] == "learning"


def _offset(meters_north: float) -> float:
    return HOME_LAT + meters_north / 111_195


async def test_leave_approach_and_house(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """Leaving and approaching changes probabilities; house aggregates correctly."""
    coordinator = loaded_entry.runtime_data

    # Bob leaves; Alice home -> house is 100 %.
    freezer.tick(timedelta(minutes=1))
    hass.states.async_set(BOB, "not_home", person_attrs("Bob", _offset(20_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert coordinator.persons[BOB].is_home is False
    assert coordinator.persons[BOB].left_at is not None
    house = hass.states.get("sensor.house_return_probability")
    assert float(house.state) == 100
    assert house.attributes["persons_home"] == [ALICE]

    # Alice leaves too -> house = (1 - rho)(1 - prod(1 - p_i)) + rho max p_i (0.7.0)
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(20_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    data = coordinator.data
    p_alice = data.persons[ALICE].prediction.probability
    p_bob = data.persons[BOB].prediction.probability
    rho = data.house.rho
    assert rho == coordinator.co_arrival.rho() == 1 / 3  # nothing learnt yet: the prior
    expected = (1 - rho) * (1 - (1 - p_alice) * (1 - p_bob)) + rho * max(p_alice, p_bob)
    house = hass.states.get("sensor.house_return_probability")
    assert house.attributes["occupied"] is False
    assert float(house.state) == round(expected * 100, 1)
    assert float(hass.states.get("sensor.alice_return_probability").state) == round(
        p_alice * 100, 1
    )
    distance_before = data.persons[ALICE].prediction.distance_m
    assert distance_before is not None and distance_before > 19_000

    # Alice drives home at ~60 km/h: fixes every minute through the tracker.
    distance = 20_000.0
    for _ in range(8):
        freezer.tick(timedelta(minutes=1))
        distance -= 1_000
        hass.states.async_set(
            "device_tracker.alice_phone",
            "not_home",
            {"latitude": _offset(distance), "longitude": HOME_LON, "gps_accuracy": 15},
        )
        await hass.async_block_till_done()
    # A low-accuracy fix is discarded.
    hass.states.async_set(
        "device_tracker.alice_phone",
        "not_home",
        {"latitude": _offset(50_000), "longitude": HOME_LON, "gps_accuracy": 900},
    )
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    alice = coordinator.data.persons[ALICE]
    assert alice.prediction.distance_m < distance_before
    assert alice.prediction.approach_speed_kmh is not None
    assert alice.prediction.approach_speed_kmh > 30
    assert alice.prediction.probability > p_alice
    attrs = hass.states.get("binary_sensor.alice_returning").attributes
    assert attrs["approach_speed_kmh"] > 30
    assert "km" in attrs["reason"]

    # Alice arrives -> house back to 100 %, transition fed to the model.
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert float(hass.states.get("sensor.house_return_probability").state) == 100
    assert coordinator.persons[ALICE].fixes == type(coordinator.persons[ALICE].fixes)()


async def test_return_event_rising_edge(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """The return event fires once on the rising edge."""
    hass.config_entries.async_update_entry(
        loaded_entry, options={**loaded_entry.options, CONF_RETURN_THRESHOLD: 0.0}
    )
    # OptionsFlowWithReload reloads only through the flow: reload explicitly.
    assert await hass.config_entries.async_reload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    coordinator = loaded_entry.runtime_data
    events = async_capture_events(hass, EVENT_RETURN_DETECTED)
    legacy = async_capture_events(hass, LEGACY_EVENT_RETURN_DETECTED)

    freezer.tick(timedelta(minutes=1))
    hass.states.async_set(BOB, "not_home", person_attrs("Bob", _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    await coordinator.async_refresh()
    await hass.async_block_till_done()

    assert len(events) == 1
    data = events[0].data
    # the old name's event too, same data, for automations written before 1.0
    assert [e.data for e in legacy] == [data]
    assert LEGACY_EVENT_RETURN_DETECTED == "home_return_predictor_return_detected"
    assert data["person"] == BOB
    assert data["name"] == "Bob"
    assert data["mode"] == "learning"
    assert data["advisory"] is True
    assert 0 <= data["probability"] <= 1
    assert hass.states.get("binary_sensor.bob_returning").state == "on"
    house = hass.states.get("binary_sensor.house_someone_returning")
    assert house.state == "on"
    assert house.attributes["returning_persons"] == [BOB]
    assert house.attributes["returning_names"] == ["Bob"]
    # advisory is informative only: learning still turns the sensors on (see README).
    assert house.attributes["advisory"] is True
    assert hass.states.get("binary_sensor.bob_returning").attributes["advisory"] is True


# ------------------------------------------------------------------ Task 16
async def _setup_with(hass: HomeAssistant, options: dict) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Return Predictor",
        unique_id=DOMAIN,
        data={CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: "zone.home"},
        options=options,
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def _absence(
    hass: HomeAssistant, coordinator, freezer: FrozenDateTimeFactory, hours: float = 2
) -> None:
    """Alice leaves now, comes back after ``hours``, the stay is confirmed."""
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    freezer.tick(timedelta(hours=hours))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))
    await coordinator.async_refresh()


@pytest.mark.parametrize(("workday", "expected"), [("off", "r"), ("on", "w")])
async def test_a_workday_sensor_off_stamps_the_departure_rest(
    hass: HomeAssistant,
    setup_home: None,
    freezer: FrozenDateTimeFactory,
    workday: str,
    expected: str,
) -> None:
    freezer.move_to("2026-12-02 17:00:00+00:00")  # a Wednesday, everywhere
    hass.states.async_set("binary_sensor.workday", workday)
    entry = await _setup_with(hass, {CONF_DAY_TYPE_SENSORS: ["binary_sensor.workday"]})
    coordinator = entry.runtime_data
    await _absence(hass, coordinator, freezer)
    episodes = coordinator.persons[ALICE].model.store.all()
    assert len(episodes) == 1 and episodes[0].day_type == expected


async def test_an_inverted_workday_sensor_on_is_rest(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to("2026-12-02 17:00:00+00:00")
    hass.states.async_set("binary_sensor.holiday_today", "on")
    entry = await _setup_with(
        hass,
        {CONF_DAY_TYPE_SENSORS: ["binary_sensor.holiday_today"], CONF_DAY_TYPE_INVERT: True},
    )
    await _absence(hass, entry.runtime_data, freezer)
    assert entry.runtime_data.persons[ALICE].model.store.all()[0].day_type == "r"


@pytest.mark.parametrize(
    ("first", "second", "expected"), [("off", "on", "r"), ("on", "off", "r"), ("off", "off", "w")]
)
async def test_two_calendars_are_ored(
    hass: HomeAssistant,
    setup_home: None,
    freezer: FrozenDateTimeFactory,
    first: str,
    second: str,
    expected: str,
) -> None:
    freezer.move_to("2026-12-02 17:00:00+00:00")
    hass.states.async_set("calendar.holidays", first)
    hass.states.async_set("calendar.leave", second)
    entry = await _setup_with(
        hass, {CONF_DAY_TYPE_CALENDARS: ["calendar.holidays", "calendar.leave"]}
    )
    await _absence(hass, entry.runtime_data, freezer)
    assert entry.runtime_data.persons[ALICE].model.store.all()[0].day_type == expected


async def test_a_0_7_0_holiday_calendar_is_still_a_day_type_source(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    freezer.move_to("2026-12-02 17:00:00+00:00")
    hass.states.async_set("calendar.holidays", "on")
    entry = await _setup_with(hass, {CONF_HOLIDAY_CALENDAR: "calendar.holidays"})
    await _absence(hass, entry.runtime_data, freezer)
    assert entry.runtime_data.persons[ALICE].model.store.all()[0].day_type == "r"


async def test_on_trip_turns_on_after_the_trip_hours(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    coordinator = loaded_entry.runtime_data
    assert hass.states.get("binary_sensor.alice_on_trip").state == "off"
    hass.states.async_set(ALICE, "not_home", {"friendly_name": "Alice"})  # no GPS
    await hass.async_block_till_done()
    freezer.tick(timedelta(hours=35))
    await coordinator.async_refresh()
    assert hass.states.get("binary_sensor.alice_on_trip").state == "off"
    buffered = len(coordinator.persons[ALICE].model.open_buffer())
    assert buffered > 0
    freezer.tick(timedelta(hours=1, minutes=10))
    await coordinator.async_refresh()
    assert hass.states.get("binary_sensor.alice_on_trip").state == "on"
    # no landmarks are recorded on a trip
    assert len(coordinator.persons[ALICE].model.open_buffer()) == buffered


async def test_on_trip_turns_on_when_home_is_more_than_six_hours_away(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    coordinator = loaded_entry.runtime_data
    freezer.tick(timedelta(minutes=1))
    hass.states.async_set(BOB, "not_home", person_attrs("Bob", _offset(500_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert hass.states.get("binary_sensor.bob_on_trip").state == "off"  # 5.6 h at 90 km/h
    freezer.tick(timedelta(minutes=30))
    hass.states.async_set(BOB, "not_home", person_attrs("Bob", _offset(600_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    state = hass.states.get("binary_sensor.bob_on_trip")
    assert state.state == "on"
    assert state.attributes["min_travel_minutes"] > 360
    # back home: off
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert hass.states.get("binary_sensor.bob_on_trip").state == "off"


ANNOUNCED = "datetime.house_expected_return"


async def _announce(hass: HomeAssistant, when) -> None:
    await hass.services.async_call(
        "datetime", "set_value", {"entity_id": ANNOUNCED, "datetime": when}, blocking=True
    )
    await hass.async_block_till_done()


async def test_the_announced_return_is_the_house_distribution(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    coordinator = loaded_entry.runtime_data
    assert hass.states.get(ANNOUNCED).state == "unknown"
    for person, name in ((ALICE, "Alice"), (BOB, "Bob")):
        hass.states.async_set(person, "not_home", person_attrs(name, _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert hass.states.get("sensor.house_next_arrival").attributes["source"] != "announced"

    when = (dt_util.utcnow() + timedelta(days=3, hours=4)).replace(microsecond=0)
    await _announce(hass, when)
    assert dt_util.parse_datetime(hass.states.get(ANNOUNCED).state) == when
    nxt = hass.states.get("sensor.house_next_arrival")
    assert dt_util.parse_datetime(nxt.state) == when
    assert nxt.attributes["source"] == "announced"
    assert set(nxt.attributes["quantiles"].values()) == {when.isoformat()}
    # every house number comes from the same distribution (A16)
    house = coordinator.data.house
    assert house.announced == when
    assert house.probability == house.arrival.cdf(coordinator.model_config.horizon_minutes) == 0
    assert float(hass.states.get("sensor.house_return_probability").state) == 0
    absence = float(hass.states.get("sensor.house_expected_absence").state)
    assert absence == round((when - house.arrival_now).total_seconds() / 3600, 2)
    # within the horizon: probability 1 and the ETA is the announced time
    freezer.move_to(when - timedelta(minutes=30))
    await coordinator.async_refresh()
    assert float(hass.states.get("sensor.house_return_probability").state) == 100
    assert dt_util.parse_datetime(hass.states.get("sensor.house_next_return_eta").state) == when

    # an arrival clears it
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert hass.states.get(ANNOUNCED).state == "unknown"
    assert coordinator.announced_return is None
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert hass.states.get("sensor.house_next_arrival").attributes["source"] != "announced"


async def test_an_announced_return_set_while_home_waits_for_the_empty_house(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    coordinator = loaded_entry.runtime_data
    when = (dt_util.utcnow() + timedelta(days=2)).replace(microsecond=0)
    await _announce(hass, when)
    await coordinator.async_refresh()
    assert coordinator.announced_return == when  # someone home: kept, not used
    for person, name in ((ALICE, "Alice"), (BOB, "Bob")):
        hass.states.async_set(person, "not_home", person_attrs(name, _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert dt_util.parse_datetime(hass.states.get("sensor.house_next_arrival").state) == when


async def test_a_past_announced_return_is_ignored(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    coordinator = loaded_entry.runtime_data
    for person, name in ((ALICE, "Alice"), (BOB, "Bob")):
        hass.states.async_set(person, "not_home", person_attrs(name, _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await _announce(hass, dt_util.utcnow() + timedelta(hours=1))
    freezer.tick(timedelta(hours=2))
    await coordinator.async_refresh()
    assert coordinator.data.house.announced is None
    assert hass.states.get("sensor.house_next_arrival").attributes["source"] != "announced"


HOUSE_IDS = (
    "sensor.house_return_probability",
    "sensor.house_next_return_eta",
    "binary_sensor.house_someone_returning",
    "sensor.house_next_arrival",
    "sensor.house_expected_absence",
)


def _house_states(hass: HomeAssistant) -> dict[str, tuple[str, dict]]:
    return {e: (hass.states.get(e).state, dict(hass.states.get(e).attributes)) for e in HOUSE_IDS}


async def test_an_announced_return_acts_while_learning_and_beyond_the_horizon(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """Task 18 fix round 1 (I1): an announced return 5 h ahead, with the house in
    learning, is published as a non-advisory return at that time (the house ETA
    without its 25 % gate, and one ``announced`` candidate), so the VTherm blueprint
    with "act only in live mode" pre-heats for it; clearing it restores the house
    entities exactly."""
    coordinator = loaded_entry.runtime_data
    for person, name in ((ALICE, "Alice"), (BOB, "Bob")):
        hass.states.async_set(person, "not_home", person_attrs(name, _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    before = _house_states(hass)
    assert before["sensor.house_next_arrival"][1]["advisory"] is True  # learning
    persons_before = {
        e: hass.states.get(e).state for e in hass.states.async_entity_ids() if "alice" in e
    }

    when = (dt_util.utcnow() + timedelta(hours=5)).replace(microsecond=0)
    await _announce(hass, when)
    nxt = hass.states.get("sensor.house_next_arrival")
    assert dt_util.parse_datetime(nxt.state) == when
    assert nxt.attributes["advisory"] is False and nxt.attributes["mode"] == "live"
    assert nxt.attributes["source"] == "announced"
    eta = hass.states.get("sensor.house_next_return_eta")
    assert dt_util.parse_datetime(eta.state) == when  # beyond the horizon, no 25 % gate
    assert eta.attributes["source"] == "announced"
    assert eta.attributes["announced"] == when.isoformat()
    assert eta.attributes["candidates"] == [
        {
            "person": None,
            "probability": 100.0,
            "eta": when.isoformat(),
            "advisory": False,
            "source": "announced",
        }
    ]
    # the blueprint's "act only in live mode" reads the returning sensor
    returning = hass.states.get("binary_sensor.house_someone_returning")
    assert returning.attributes["mode"] == "live" and returning.attributes["advisory"] is False
    # the probability within the horizon keeps its meaning
    assert float(hass.states.get("sensor.house_return_probability").state) == 0
    # the persons are untouched
    assert {e: hass.states.get(e).state for e in persons_before} == persons_before

    await coordinator.async_set_announced_return(None)
    await hass.async_block_till_done()
    assert _house_states(hass) == before


async def test_an_expired_announced_return_restores_the_house(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    coordinator = loaded_entry.runtime_data
    for person, name in ((ALICE, "Alice"), (BOB, "Bob")):
        hass.states.async_set(person, "not_home", person_attrs(name, _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await _announce(hass, dt_util.utcnow() + timedelta(hours=1))
    assert hass.states.get("sensor.house_next_return_eta").attributes["source"] == "announced"
    freezer.tick(timedelta(hours=2))
    await coordinator.async_refresh()
    eta = hass.states.get("sensor.house_next_return_eta")
    assert "source" not in eta.attributes and "announced" not in eta.attributes
    assert all(c["person"] is not None for c in eta.attributes["candidates"])
    assert eta.attributes["mode"] == "learning"


# ------------------------------------------------------------ fix round 1
async def test_landmarks_of_a_trip_by_the_bound_score_what_was_served(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """I2: 7 h away (on trip by the bound only), back after 20 h: a routine absence
    whose record keeps the served values (near zero), not the habit replay."""
    coordinator = loaded_entry.runtime_data
    freezer.tick(timedelta(minutes=1))
    for i in range(20 * 6):
        north = 630_000 + (i % 2)  # a fresh fix every 10 min, 7 h at 90 km/h
        hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(north), HOME_LON))
        await hass.async_block_till_done()
        await coordinator.async_refresh()
        if i == 0:
            assert hass.states.get("binary_sensor.alice_on_trip").state == "on"
        freezer.tick(timedelta(minutes=10))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))
    await coordinator.async_refresh()
    model = coordinator.persons[ALICE].model
    assert [e.kind for e in model.store.all()] == ["e"]
    (record,) = model.records()
    assert record.served is not None and len(record.served) == record.n
    assert max(record.served) <= 2  # what was published: home out of reach
    assert record.served != record.habit


async def test_a_restored_announced_return_set_while_the_house_stayed_occupied_is_kept(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """Phase 5 review I1: set while Bob is home, Alice comes back (the house never
    emptied, so the value was never armed and the live rule keeps it); a restart keeps
    it too: the restore follows the live rule."""
    coordinator = loaded_entry.runtime_data
    when = (dt_util.utcnow() + timedelta(days=2)).replace(microsecond=0)
    await _announce(hass, when)
    freezer.tick(timedelta(minutes=5))
    await _absence(hass, coordinator, freezer, hours=2)
    assert coordinator.announced_return == when  # the house never emptied
    assert coordinator.announced_armed_at is None
    assert await hass.config_entries.async_reload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    assert loaded_entry.runtime_data.announced_return == when


async def test_a_restored_announced_return_survives_an_arrival_before_the_house_emptied(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """Phase 5 review I1, the holiday flow: set in the morning at home, someone comes
    home after that, then everybody leaves (armed), then a restart: still in force."""
    coordinator = loaded_entry.runtime_data
    when = (dt_util.utcnow() + timedelta(days=5)).replace(microsecond=0)
    await _announce(hass, when)
    freezer.tick(timedelta(minutes=5))
    await _absence(hass, coordinator, freezer, hours=2)  # Alice back after set_at
    freezer.tick(timedelta(hours=3))
    for person, name in ((ALICE, "Alice"), (BOB, "Bob")):
        hass.states.async_set(person, "not_home", person_attrs(name, _offset(50_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert coordinator.data.house.announced == when
    armed = coordinator.announced_armed_at
    assert armed is not None and armed > coordinator.announced_set_at
    assert await hass.config_entries.async_reload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    coordinator = loaded_entry.runtime_data
    assert coordinator.announced_return == when
    assert coordinator.announced_armed_at == armed
    await coordinator.async_refresh()
    assert coordinator.data.house.announced == when


async def test_a_restored_announced_return_is_cleared_by_an_arrival_after_it_was_armed(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """An arrival after the value was armed (house empty) would have cleared it live;
    if Home Assistant was down then, the restore clears it. Never armed (or restored
    data without the ``armed_at`` key), it is kept."""
    coordinator = loaded_entry.runtime_data
    armed = dt_util.utcnow()
    freezer.tick(timedelta(minutes=5))
    await _absence(hass, coordinator, freezer, hours=2)  # Alice arrives after ``armed``
    when = (dt_util.utcnow() + timedelta(days=2)).replace(microsecond=0)
    await coordinator.async_restore_announced_return(when, armed, armed)
    assert coordinator.announced_return is None
    # armed after the last arrival: kept
    await coordinator.async_restore_announced_return(when, armed, dt_util.utcnow())
    assert coordinator.announced_return == when
    await coordinator.async_set_announced_return(None)
    # never armed (or the older format, without the key): kept, like the live rule
    await coordinator.async_restore_announced_return(when, armed, None)
    assert coordinator.announced_return == when


async def test_a_restored_announced_return_in_the_past_is_cleared(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    coordinator = loaded_entry.runtime_data
    for person, name in ((ALICE, "Alice"), (BOB, "Bob")):
        hass.states.async_set(person, "not_home", person_attrs(name, _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await _announce(hass, (dt_util.utcnow() + timedelta(hours=1)).replace(microsecond=0))
    freezer.tick(timedelta(hours=2))
    await coordinator.async_refresh()
    assert coordinator.announced_return is not None  # past, ignored, kept (house empty)
    assert await hass.config_entries.async_reload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    assert loaded_entry.runtime_data.announced_return is None


async def test_a_restored_announced_return_still_ahead_is_kept(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    when = (dt_util.utcnow() + timedelta(days=2)).replace(microsecond=0)
    await _announce(hass, when)
    assert await hass.config_entries.async_reload(loaded_entry.entry_id)
    await hass.async_block_till_done()
    assert loaded_entry.runtime_data.announced_return == when


async def test_the_person_arrival_sensor(
    hass: HomeAssistant, loaded_entry: MockConfigEntry, freezer: FrozenDateTimeFactory
) -> None:
    """Spec §4.11: ``sensor.<p>_arrival``, the person's arrival at the configured
    quantile, with ``quantiles`` and ``cdf`` like the house's next arrival; its q50 is
    the person's ETA. Unknown at home."""
    coordinator = loaded_entry.runtime_data
    assert hass.states.get("sensor.alice_arrival").state == "unknown"  # at home
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _offset(5_000), HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    state = hass.states.get("sensor.alice_arrival")
    result = coordinator.data.persons[ALICE]
    dist, now = result.arrival, result.arrival_now
    assert dist is not None and now is not None
    q = coordinator.arrival_quantile
    expected = now + timedelta(minutes=max(dist.quantile(q), 2.0))
    assert abs((dt_util.parse_datetime(state.state) - expected).total_seconds()) <= 1
    attrs = state.attributes
    assert attrs["quantile"] == q
    assert set(attrs["quantiles"]) == {"q10", "q25", "q50", "q75", "q90"}
    eta = result.prediction.eta
    assert abs((dt_util.parse_datetime(attrs["quantiles"]["q50"]) - eta).total_seconds()) <= 1
    assert [m for m, _ in attrs["cdf"]] == [15, 30, 60, 90, 120, 180, 240, 360, 480, 720, 1440]
    assert attrs["cdf"][3][1] == round(dist.cdf(90), 3)
    assert attrs["source"] == dist.source
    assert attrs["mode"] == "learning" and attrs["advisory"] is True
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert hass.states.get("sensor.alice_arrival").state == "unknown"

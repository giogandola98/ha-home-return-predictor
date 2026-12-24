"""sensor.house_next_arrival and sensor.house_expected_absence."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.const import (
    CONF_ARRIVAL_QUANTILE,
    CONF_HOME_ZONE,
    CONF_PERSONS,
    DOMAIN,
)
from custom_components.home_return_predictor.hrp_core.base import PresenceTransition
from custom_components.home_return_predictor.hrp_core.house import house_distribution

from .conftest import ALICE, BOB, HOME_LAT, HOME_LON, person_attrs

NEXT = "sensor.house_next_arrival"
ABSENCE = "sensor.house_expected_absence"


def _habits(now: datetime, hours: float) -> list[PresenceTransition]:
    """40 past days: out at the current time of day, back after ``hours``."""
    out = []
    for i in range(1, 41):
        left = now - timedelta(days=i)
        out += [
            PresenceTransition(left, False),
            PresenceTransition(left + timedelta(hours=hours), True),
        ]
    return out


async def _setup(hass: HomeAssistant, options: dict) -> MockConfigEntry:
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
    now = dt_util.utcnow()
    coordinator = entry.runtime_data
    coordinator.persons[ALICE].model.load_history(_habits(now, 6))
    coordinator.persons[BOB].model.load_history(_habits(now, 10))
    return entry


async def _leave(hass: HomeAssistant, person: str, name: str) -> None:
    lat = HOME_LAT + 3_000 / 111_195
    hass.states.async_set(person, "not_home", person_attrs(name, lat, HOME_LON))
    await hass.async_block_till_done()


async def test_house_arrival_sensors(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    entry = await _setup(hass, {})
    coordinator = entry.runtime_data
    await coordinator.async_refresh()
    # someone home: unknown
    assert hass.states.get(NEXT).state == "unknown"
    assert hass.states.get(ABSENCE).state == "unknown"
    assert hass.states.get(NEXT).attributes["quantile"] == 0.25

    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=1))
    await coordinator.async_refresh()
    now = dt_util.utcnow()
    state = hass.states.get(NEXT)
    arrival = dt_util.parse_datetime(state.state)
    # Alice is habitually back 6 h after leaving: 5 h from now (q25 a bit earlier)
    assert now < arrival < now + timedelta(hours=5, minutes=30)
    assert arrival > now + timedelta(hours=3)
    attrs = state.attributes
    assert set(attrs["quantiles"]) == {"q10", "q25", "q50", "q75", "q90"}
    assert attrs["quantiles"]["q25"] == state.state
    assert [m for m, _ in attrs["cdf"]] == [15, 30, 60, 90, 120, 180, 240, 360, 480, 720, 1440]
    probs = [p for _, p in attrs["cdf"]]
    assert probs == sorted(probs) and probs[0] < 0.05 and probs[-1] > 0.9
    assert attrs["source"] in ("habit", "gps")
    assert set(attrs["persons"]) == {ALICE, BOB}
    assert attrs["persons"][ALICE]["q50"] < attrs["persons"][BOB]["q50"]
    # 0.5.0: maturity is scored on the stored episodes, so 40 regular days of history
    # are enough to go live (the v0.4 log-based maturity started at 0: learning).
    assert attrs["mode"] == "live" and attrs["advisory"] is False

    absence = hass.states.get(ABSENCE)
    assert 4.0 < float(absence.state) < 6.0  # median remaining empty time (hours)
    assert absence.attributes["unit_of_measurement"] == "h"
    assert absence.attributes["q25"] <= float(absence.state) <= absence.attributes["q75"]
    assert absence.attributes["absence_class"] == "day"
    assert dt_util.parse_datetime(absence.attributes["empty_since"]) < now

    # the old ETA sensor keeps its 90-min gate (nothing changes for its users)
    assert hass.states.get("sensor.house_next_return_eta").state == "unknown"

    # Alice comes back: unknown again
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert hass.states.get(NEXT).state == "unknown"
    assert hass.states.get(ABSENCE).state == "unknown"


async def test_arrival_quantile_option(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    entry = await _setup(hass, {CONF_ARRIVAL_QUANTILE: 0.75})
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=1))
    await coordinator.async_refresh()
    state = hass.states.get(NEXT)
    assert state.attributes["quantile"] == 0.75
    assert state.state == state.attributes["quantiles"]["q75"]


async def test_next_arrival_is_the_configured_quantile_of_the_served_distributions(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """0.6.0: each person serves one distribution (its F(H) is the probability); the
    house is the first arrival of those (0.7.0: with the co-arrival share), and the
    sensor its configured quantile."""
    entry = await _setup(hass, {CONF_ARRIVAL_QUANTILE: 0.5})
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=1))
    await coordinator.async_refresh()
    data = coordinator.data
    served = {}
    for pid in (ALICE, BOB):
        result = data.persons[pid]
        dist = result.prediction.distribution
        assert dist is not None and result.arrival is dist
        assert result.prediction.probability == dist.cdf(coordinator.model_config.horizon_minutes)
        served[pid] = dist
    # 0.7.0: the first arrival mixes independence and joint returns (spec §4.8)
    house = house_distribution(served, data.house.rho, set())
    assert data.house.arrival.values == house.values
    minutes = house.quantile(0.5)
    state = hass.states.get(NEXT).state
    expected = data.house.arrival_now + timedelta(minutes=max(minutes, 2))
    assert abs(dt_util.parse_datetime(state) - expected) < timedelta(seconds=1)


async def test_published_probability_state_is_f_of_h(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """A16 at the sensor: the published state is F(H) of the served distribution."""
    entry = await _setup(hass, {})
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    horizon = coordinator.model_config.horizon_minutes
    for _ in range(4):  # a few updates along the absence
        freezer.tick(timedelta(minutes=50))
        await coordinator.async_refresh()
        await hass.async_block_till_done()
        dist = coordinator.data.persons[ALICE].prediction.distribution
        state = float(hass.states.get("sensor.alice_return_probability").state)
        assert state == round(dist.cdf(horizon) * 100, 1)


# ------------------------------------------------------- Task 15: spec §4.8
def _house_dist(coordinator):
    data = coordinator.data
    served = {pid: r.arrival for pid, r in data.persons.items() if r.arrival is not None}
    return house_distribution(served, data.house.rho, {frozenset(g) for g in data.house.together})


async def test_every_house_number_is_read_from_one_distribution(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """A16 for the house: probability, ETA, next arrival and expected absence all come
    from the served house distribution ``(1 - rho) F_ind + rho F_max``."""
    entry = await _setup(hass, {})
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    horizon = coordinator.model_config.horizon_minutes
    for _ in range(3):
        freezer.tick(timedelta(hours=2))
        await coordinator.async_refresh()
        await hass.async_block_till_done()
        house = coordinator.data.house
        dist = house.arrival
        assert dist is not None and dist.values == _house_dist(coordinator).values
        assert 0 < house.rho < 1
        assert house.probability == dist.cdf(horizon)
        assert house.away_probability == dist.cdf(horizon)
        state = float(hass.states.get("sensor.house_return_probability").state)
        assert state == round(dist.cdf(horizon) * 100, 1)
        median = dist.quantile(0.5)
        if dist.cdf(horizon) >= 0.25 and median is not None:
            assert house.next_eta == house.arrival_now + timedelta(minutes=median)
        else:
            assert house.next_eta is None
        absence = hass.states.get(ABSENCE)
        assert float(absence.state) == round(median / 60.0, 2)
    # someone home: the ETA and the away probability still come from the away persons'
    # house distribution; the empty-house sensors are unknown
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    house = coordinator.data.house
    assert house.probability == 1.0 and house.arrival is None
    bob = coordinator.data.persons[BOB].arrival
    assert house.away_probability == bob.cdf(horizon)


async def test_co_arrival_share_is_learnt_live_and_stored(
    hass: HomeAssistant,
    setup_home: None,
    freezer: FrozenDateTimeFactory,
    hass_storage: dict,
) -> None:
    entry = await _setup(hass, {})
    coordinator = entry.runtime_data
    await coordinator.async_wait_rescore()  # the warm-up from the stored absences
    start = (coordinator.co_arrival.joint, coordinator.co_arrival.total)
    await _leave(hass, ALICE, "Alice")
    freezer.tick(timedelta(minutes=30))  # not together (fix round 1: left together is)
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=2))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=3))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))  # 3 min later: together
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))  # Phase 4: counted once both absences closed
    await coordinator.async_refresh()
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (
        start[0] + 1,
        start[1] + 1,
    )
    # out again; Bob back first, Alice 20 min later: not together (resolved on update)
    await _leave(hass, ALICE, "Alice")
    freezer.tick(timedelta(minutes=30))
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=1))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=6))
    await coordinator.async_refresh()
    freezer.tick(timedelta(minutes=14))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))
    await coordinator.async_refresh()
    co = coordinator.co_arrival
    assert (co.joint, co.total) == (start[0] + 1, start[1] + 2)
    assert coordinator.data.house.rho == pytest.approx(co.rho())
    await hass.config_entries.async_unload(entry.entry_id)
    stored = hass_storage[f"{DOMAIN}.{entry.entry_id}"]["data"]
    assert stored["house"] == {"co": {"j": co.joint, "n": co.total}, "u": coordinator._co.until}


def _drive_attrs(name: str, north_m: float, east_m: float = 0.0) -> dict:
    return person_attrs(name, HOME_LAT + north_m / 111_195, HOME_LON + east_m / 78_600)


async def test_two_persons_in_the_same_car_count_as_one(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    entry = await _setup(hass, {})
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=3))
    for minute in range(6):  # both drive home together at 50 km/h, 80 m apart
        north = 9_000 - 833 * minute
        hass.states.async_set(ALICE, "not_home", _drive_attrs("Alice", north))
        freezer.tick(timedelta(seconds=40))
        # Bob's phone reports 40 s later, 80 m behind in the same car
        hass.states.async_set(BOB, "not_home", _drive_attrs("Bob", north - 833 * 40 / 60 + 80, 30))
        freezer.tick(timedelta(seconds=20))
        await hass.async_block_till_done()
    await coordinator.async_refresh()
    house = coordinator.data.house
    assert house.together == [[ALICE, BOB]]
    a, b = (coordinator.data.persons[p].arrival for p in (ALICE, BOB))
    assert house.arrival.values == pytest.approx(
        [max(x, y) for x, y in zip(a.values, b.values, strict=True)]
    )
    assert hass.states.get("sensor.house_return_probability").attributes["together"] == [
        [ALICE, BOB]
    ]
    # Bob parks 5 km away: no longer together
    for _ in range(6):
        hass.states.async_set(BOB, "not_home", _drive_attrs("Bob", 5_000, 5_000))
        freezer.tick(timedelta(minutes=1))
        hass.states.async_set(ALICE, "not_home", _drive_attrs("Alice", 4_000))
        await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert coordinator.data.house.together == []


async def test_co_arrival_is_warmed_from_the_stored_absences(
    hass: HomeAssistant, setup_home: None
) -> None:
    """A store without the house block (0.6.0 and older): the share is counted once
    from the stored absences, in the background, then stored."""
    now = dt_util.utcnow()
    history = {}
    for pid, late in ((ALICE, 0), (BOB, 2)):  # Bob 2 min after Alice: together
        rows = []
        for i in range(1, 21):
            left = now - timedelta(days=i, hours=10)
            rows += [
                PresenceTransition(left + timedelta(minutes=10 * (pid == BOB)), False),
                PresenceTransition(left + timedelta(hours=8, minutes=late), True),
            ]
        history[pid] = (rows, [])

    async def _history(_hass, person_id, *_args, **_kwargs):
        return history[person_id]

    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Return Predictor",
        unique_id=DOMAIN,
        data={CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: "zone.home"},
    )
    entry.add_to_hass(hass)
    with patch(
        "custom_components.home_return_predictor.coordinator.async_load_person_history",
        side_effect=_history,
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        coordinator = entry.runtime_data
        await coordinator.async_wait_rescore()
    co = coordinator.co_arrival
    assert (co.joint, co.total) == (20, 20)
    await coordinator.async_refresh()  # the next update serves it
    assert coordinator.data.house.rho == pytest.approx(21 / 23)


async def test_coordinates_never_reach_store_or_diagnostics(
    hass: HomeAssistant,
    setup_home: None,
    freezer: FrozenDateTimeFactory,
    hass_storage: dict,
) -> None:
    from custom_components.home_return_predictor.diagnostics import (
        async_get_config_entry_diagnostics,
    )

    entry = await _setup(hass, {})
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    sent = []
    for minute in range(5):
        north = 7_654.321 - 700 * minute
        attrs = _drive_attrs("Alice", north, 1_234.5)
        sent += [attrs["latitude"], attrs["longitude"]]
        hass.states.async_set(ALICE, "not_home", attrs)
        hass.states.async_set(BOB, "not_home", _drive_attrs("Bob", north, 1_234.5))
        freezer.tick(timedelta(minutes=1))
        await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert coordinator.persons[ALICE].fixes[-1].latitude is not None  # runtime only
    diagnostics = await async_get_config_entry_diagnostics(hass, entry)
    await hass.config_entries.async_unload(entry.entry_id)
    text = json.dumps(diagnostics, default=str) + json.dumps(
        hass_storage[f"{DOMAIN}.{entry.entry_id}"]["data"]
    )
    for value in sent:
        assert f"{value}"[:9] not in text
    assert "latitude" not in text and "longitude" not in text


async def test_a_live_co_arrival_during_the_warm_up_is_kept(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """Snapshot rule: the stored absences are counted without any lock; an arrival seen
    meanwhile is added on top of the count instead of being lost."""
    import threading

    from custom_components.home_return_predictor import coordinator as module
    from custom_components.home_return_predictor.hrp_core.house import (
        CoArrival,
        CoArrivalLearner,
    )

    started, release = threading.Event(), threading.Event()

    def _slow_count(columns, until):  # noqa: ANN001, ANN202
        started.set()
        release.wait(5)
        return CoArrivalLearner(co=CoArrival(joint=3, total=10), until=until)

    entry = await _setup(hass, {})  # the history goes in after the warm-up started
    coordinator = entry.runtime_data
    await coordinator.async_wait_rescore()
    coordinator._co_warm_owed = True  # as after an upgrade: owed, history stored
    await coordinator._async_snapshot_dirty()
    with patch.object(module, "_warm_co_arrival", _slow_count):
        task = hass.async_create_task(coordinator._async_warm_co_arrival())
        await hass.async_add_executor_job(started.wait, 5)
        await _leave(hass, ALICE, "Alice")
        freezer.tick(timedelta(minutes=30))  # apart (left together is no observation)
        await _leave(hass, BOB, "Bob")
        freezer.tick(timedelta(hours=1))
        hass.states.async_set(ALICE, "home", person_attrs("Alice"))
        await hass.async_block_till_done()
        freezer.tick(timedelta(minutes=1))
        hass.states.async_set(BOB, "home", person_attrs("Bob"))
        await hass.async_block_till_done()
        release.set()
        await task
    freezer.tick(timedelta(minutes=10))  # counted live from where the warm-up stopped
    await coordinator.async_refresh()
    co = coordinator.co_arrival
    assert (co.joint, co.total) == (4, 11)
    assert not coordinator._co_warm_owed


# ------------------------------------------------------------------ fix round 1
async def _plain_setup(hass: HomeAssistant, persons: list[str]) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Return Predictor",
        unique_id=DOMAIN,
        data={CONF_PERSONS: persons, CONF_HOME_ZONE: "zone.home"},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    await entry.runtime_data.async_wait_rescore()
    return entry


async def test_a_presence_flap_of_the_first_arrival_is_one_observation(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """I2: Alice comes home, flaps out and in again, Bob arrives: one joint arrival,
    the same count the warm-up gets from the stored absences."""
    from custom_components.home_return_predictor.coordinator import _warm_co_arrival

    entry = await _plain_setup(hass, [ALICE, BOB])
    coordinator = entry.runtime_data
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (0, 0)
    await _leave(hass, ALICE, "Alice")
    freezer.tick(timedelta(minutes=30))
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=2))
    for state in ("home", "not_home", "home"):  # the flap at the zone edge
        attrs = person_attrs("Alice") if state == "home" else _drive_attrs("Alice", 150)
        hass.states.async_set(ALICE, state, attrs)
        await hass.async_block_till_done()
        freezer.tick(timedelta(minutes=1))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=30))  # both stays confirmed: the absences close
    await coordinator.async_refresh()
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (1, 1)
    await coordinator._async_snapshot_dirty()
    columns = {pid: rt.snapshot["episodes"] for pid, rt in coordinator.persons.items()}
    warm = _warm_co_arrival(columns, dt_util.utcnow().timestamp()).co
    assert (warm.joint, warm.total) == (1, 1)


async def test_arrivals_in_the_same_car_do_not_teach_rho(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """I4: a pair co-located in the 10 min before the first arrival is not an
    observation (the car is handled by the co-location, not by rho)."""
    entry = await _plain_setup(hass, [ALICE, BOB])
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    freezer.tick(timedelta(minutes=30))  # apart: only the GPS says "same car"
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=3))
    for minute in range(6):
        north = 5_000 - 833 * minute
        hass.states.async_set(ALICE, "not_home", _drive_attrs("Alice", north))
        freezer.tick(timedelta(seconds=40))
        hass.states.async_set(BOB, "not_home", _drive_attrs("Bob", north - 555 + 80, 30))
        freezer.tick(timedelta(seconds=20))
        await hass.async_block_till_done()
        await coordinator.async_refresh()
    assert coordinator.data.house.together == [[ALICE, BOB]]
    freezer.tick(timedelta(minutes=2))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))
    await coordinator.async_refresh()
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (0, 0)


async def test_co_arrival_attribute_needs_two_persons(
    hass: HomeAssistant, setup_home: None
) -> None:
    entry = await _plain_setup(hass, [ALICE])
    await entry.runtime_data.async_refresh()
    await hass.async_block_till_done()
    attrs = hass.states.get("sensor.house_return_probability").attributes
    assert "co_arrival" not in attrs and attrs["together"] == []


async def test_a_failing_colocation_test_does_not_fail_the_update(
    hass: HomeAssistant, setup_home: None, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from custom_components.home_return_predictor import coordinator as module

    entry = await _plain_setup(hass, [ALICE, BOB])
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    await _leave(hass, BOB, "Bob")
    caplog.set_level(logging.DEBUG, logger=module.__name__)
    with patch.object(module, "colocated_pairs", side_effect=ValueError("boom")):
        await coordinator.async_refresh()
        await coordinator.async_refresh()
    assert coordinator.last_update_success
    assert coordinator.data.house.together == []
    logged = [r for r in caplog.records if "co-location" in r.getMessage()]
    assert len(logged) == 1 and logged[0].levelno == logging.DEBUG
    assert str(HOME_LAT) not in logged[0].getMessage()


async def test_arrivals_of_a_pair_that_left_together_do_not_teach_rho(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """Fix round 1: left within 5 min of each other is the same car, GPS or not."""
    entry = await _plain_setup(hass, [ALICE, BOB])
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    freezer.tick(timedelta(minutes=2))
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=2))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=1))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))
    await coordinator.async_refresh()
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (0, 0)


# ------------------------------------------------------------------ Phase 4 fix wave
async def test_a_flap_of_the_person_at_home_teaches_no_co_arrival(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """I1: only confirmed absences count. Alice, at home, flaps out for a minute at the
    zone edge while Bob is away: the house was never really empty."""
    entry = await _plain_setup(hass, [ALICE, BOB])
    coordinator = entry.runtime_data
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=1))
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", HOME_LAT + 0.002, HOME_LON))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=1))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    for _ in range(3):
        freezer.tick(timedelta(minutes=10))
        await coordinator.async_refresh()
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (0, 0)


async def test_a_drive_by_blip_and_the_return_are_one_co_arrival_observation(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """I1: Alice drives by the house (home for a minute), leaves, comes back an hour
    later, Bob an hour after her: one first arrival, not joint."""
    entry = await _plain_setup(hass, [ALICE, BOB])
    coordinator = entry.runtime_data
    await _leave(hass, ALICE, "Alice")
    freezer.tick(timedelta(minutes=30))
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=2))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))  # the drive-by
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=1))
    await _leave(hass, ALICE, "Alice")
    for _ in range(6):
        freezer.tick(timedelta(minutes=10))
        await coordinator.async_refresh()
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(hours=1))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))  # counted once Bob's closes
    await hass.async_block_till_done()
    for _ in range(3):
        freezer.tick(timedelta(minutes=10))
        await coordinator.async_refresh()
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (0, 1)


async def test_co_arrival_counting_goes_on_while_one_person_fails(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """Task 16: a person whose update keeps failing no longer stalls the counting."""
    entry = await _setup(hass, {})
    coordinator = entry.runtime_data
    await coordinator.async_wait_rescore()
    start = (coordinator.co_arrival.joint, coordinator.co_arrival.total)
    await _leave(hass, ALICE, "Alice")
    freezer.tick(timedelta(minutes=30))
    await _leave(hass, BOB, "Bob")
    freezer.tick(timedelta(hours=2))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=3))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))
    model = coordinator.persons[ALICE].model
    with patch.object(model, "predict", side_effect=ValueError("broken")):
        await coordinator.async_refresh()
        assert ALICE in coordinator.data.house.persons_unknown
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == (
        start[0] + 1,
        start[1] + 1,
    )

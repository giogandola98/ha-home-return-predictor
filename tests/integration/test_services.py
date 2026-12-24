"""exclude_absences / include_absences (spec §4.5, Task 16)."""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.const import (
    CONF_HOME_ZONE,
    CONF_PERSONS,
    DOMAIN,
)
from custom_components.home_return_predictor.hrp_core.base import PresenceTransition

from .conftest import ALICE, BOB


def _history(now: datetime, offset_min: float, hours: float, days: int = 40) -> list:
    """``days`` past days: out at ``now`` + ``offset_min``, back after ``hours``."""
    out = []
    for i in range(days, 0, -1):
        left = now - timedelta(days=i, minutes=-offset_min)
        out += [
            PresenceTransition(left, False),
            PresenceTransition(left + timedelta(hours=hours), True),
        ]
    return out


async def _setup(hass: HomeAssistant) -> tuple[MockConfigEntry, datetime]:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Return Predictor",
        unique_id=DOMAIN,
        data={CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: "zone.home"},
        options={},
    )
    entry.add_to_hass(hass)
    now = dt_util.utcnow()
    # Alice out 8 h; Bob leaves an hour later and is back 3 min after her: co-arrivals
    history = {
        ALICE: (_history(now, 0, 8), []),
        BOB: (_history(now, 60, 7 + 3 / 60), []),
    }
    with patch(
        "custom_components.home_return_predictor.coordinator.async_load_person_history",
        side_effect=lambda _hass, person, *_args: history[person],
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        coordinator = entry.runtime_data
        await coordinator.async_wait_rescore()  # the bootstrap, then the co-arrival warm-up
    await coordinator.async_refresh()
    return entry, now


def _snapshot(coordinator) -> dict:
    out = {"co": (coordinator.co_arrival.joint, coordinator.co_arrival.total)}
    for pid in (ALICE, BOB):
        model = coordinator.persons[pid].model
        out[pid] = (model.records(), model.maturity(coordinator.return_threshold))
        out[pid + ".maturity_state"] = coordinator.data.persons[pid].maturity
    return out


async def _call(hass: HomeAssistant, service: str, **data) -> dict:
    response = await hass.services.async_call(
        DOMAIN, service, data, blocking=True, return_response=True
    )
    await hass.async_block_till_done()
    return response


async def test_exclude_then_include_restores_everything_exactly(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    entry, now = await _setup(hass)
    coordinator = entry.runtime_data
    before = _snapshot(coordinator)
    assert before["co"][1] > 0  # the warm-up counted the co-arrivals
    maturity_state = hass.states.get("sensor.alice_model_maturity")

    start, end = now - timedelta(days=12, hours=1), now - timedelta(days=2, hours=1)
    response = await _call(
        hass, "exclude_absences", person=[ALICE, BOB], start=start.isoformat(), end=end.isoformat()
    )
    assert response == {"changed": {ALICE: 10, BOB: 10}}
    excluded = {
        int(e.left_at.timestamp())
        for e in coordinator.persons[ALICE].model.store.all()
        if e.kind == "x"
    }
    assert len(excluded) == 10
    after = _snapshot(coordinator)
    alice_records = {r.index for r in after[ALICE][0]}
    assert not excluded & alice_records  # gone from the scores
    assert not coordinator.persons[ALICE].model.needs_rescore()
    # 40 stored absences, a window of 60: nothing older refills it
    assert after[ALICE][1].scored_absences == before[ALICE][1].scored_absences - 10
    assert after[ALICE][1] != before[ALICE][1]  # and from the maturity
    assert after["co"][1] < before["co"][1]  # and from the co-arrival counts
    assert coordinator.data.persons[ALICE].maturity == after[ALICE][1]

    response = await _call(
        hass, "include_absences", person=[ALICE, BOB], start=start.isoformat(), end=end.isoformat()
    )
    assert response == {"changed": {ALICE: 10, BOB: 10}}
    assert _snapshot(coordinator) == before
    assert hass.states.get("sensor.alice_model_maturity").attributes == maturity_state.attributes


async def test_exclusions_survive_a_restart(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    entry, now = await _setup(hass)
    coordinator = entry.runtime_data
    before = _snapshot(coordinator)
    start, end = now - timedelta(days=12, hours=1), now - timedelta(days=2, hours=1)
    await _call(
        hass, "exclude_absences", person=[ALICE], start=start.isoformat(), end=end.isoformat()
    )
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    coordinator = entry.runtime_data
    await coordinator.async_wait_rescore()
    assert coordinator.persons[ALICE].model.episode_counts()["x"] == 10
    await _call(
        hass, "include_absences", person=[ALICE], start=start.isoformat(), end=end.isoformat()
    )
    after = _snapshot(coordinator)
    assert after[ALICE] == before[ALICE]
    assert after["co"] == before["co"]


async def test_a_naive_time_is_local(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    entry, now = await _setup(hass)
    local = dt_util.as_local(now - timedelta(days=1, hours=1)).replace(tzinfo=None)
    response = await _call(
        hass,
        "exclude_absences",
        person=[ALICE],
        start=local.isoformat(),
        end=(local + timedelta(hours=2)).isoformat(),
    )
    assert response == {"changed": {ALICE: 1}}


async def test_bad_ranges_and_unknown_persons_are_refused(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    entry, now = await _setup(hass)
    with pytest.raises(ServiceValidationError):
        await _call(
            hass,
            "exclude_absences",
            person=[ALICE],
            start=now.isoformat(),
            end=(now - timedelta(days=1)).isoformat(),
        )
    with pytest.raises(ServiceValidationError):
        await _call(
            hass,
            "include_absences",
            person=["person.carol"],
            start=(now - timedelta(days=1)).isoformat(),
            end=now.isoformat(),
        )


async def test_an_include_without_the_set_aside_records_replays_them(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """I1: after a 0.7.0 round trip the stash is gone; include refills the window by
    replay, without waiting for a restart."""
    entry, now = await _setup(hass)
    coordinator = entry.runtime_data
    start, end = now - timedelta(days=12, hours=1), now - timedelta(days=2, hours=1)
    await _call(
        hass, "exclude_absences", person=[ALICE], start=start.isoformat(), end=end.isoformat()
    )
    model = coordinator.persons[ALICE].model
    model._stash.clear()  # what a save by 0.7.0 leaves
    await _call(
        hass, "include_absences", person=[ALICE], start=start.isoformat(), end=end.isoformat()
    )
    model = coordinator.persons[ALICE].model
    assert not model.needs_rescore()
    included = {int(e.left_at.timestamp()) for e in model.store.all() if start <= e.left_at < end}
    assert len(included) == 10 and included <= {r.index for r in model.records()}


async def test_reset_drops_the_co_arrival_shift_of_that_person(
    hass: HomeAssistant, setup_home: None, freezer: FrozenDateTimeFactory
) -> None:
    """Minor 2: the exclusions' shift is kept per person; a reset forgets its own."""
    entry, now = await _setup(hass)
    coordinator = entry.runtime_data
    raw = (coordinator._co.co.joint, coordinator._co.co.total)
    for person, days in ((ALICE, 12), (BOB, 30)):
        start, end = now - timedelta(days=days, hours=1), now - timedelta(days=days - 5, hours=1)
        await _call(
            hass, "exclude_absences", person=[person], start=start.isoformat(), end=end.isoformat()
        )
    both = (coordinator.co_arrival.joint, coordinator.co_arrival.total)
    assert both[1] < raw[1] - 5
    await hass.services.async_call(DOMAIN, "reset", {"person": [ALICE]}, blocking=True)
    after = (coordinator.co_arrival.joint, coordinator.co_arrival.total)
    assert raw[1] > after[1] > both[1]  # Bob's shift stays
    await hass.services.async_call(DOMAIN, "reset", {"person": [BOB]}, blocking=True)
    assert (coordinator.co_arrival.joint, coordinator.co_arrival.total) == raw

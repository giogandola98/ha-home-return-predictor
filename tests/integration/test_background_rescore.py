"""The replay of a stored maturity window runs on a snapshot, outside the locks."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.const import (
    CONF_HOME_ZONE,
    CONF_PERSONS,
    DOMAIN,
    STORAGE_VERSION,
)
from custom_components.home_return_predictor.hrp_core import model as model_module
from custom_components.home_return_predictor.hrp_core.base import (
    ModelConfig,
    PresenceTransition,
)
from custom_components.home_return_predictor.hrp_core.model import PersonModel
from custom_components.home_return_predictor.hrp_core.synthetic import (
    DEFAULT_TZ,
    fixed_schedule_person,
    replay_online,
)

from .conftest import ALICE, BOB, HOME_LAT, HOME_LON, person_attrs

ENTRY_ID = "rescore_entry"
KEY = f"{DOMAIN}.{ENTRY_ID}"


def _stale_block(seed: int) -> dict[str, Any]:
    """A stored person whose records must be replayed (no ``scores`` block)."""
    model = PersonModel(ModelConfig(timezone=DEFAULT_TZ))
    for _ in replay_online(model, fixed_schedule_person(days=30, seed=seed)):
        pass
    block = model.to_dict()
    del block["scores"]
    block.update(
        mode="auto",
        presence={"is_home": True, "left_at": None, "event_left_at": None},
        bootstrapped=True,
    )
    return block


async def _setup(hass: HomeAssistant, persons: dict[str, dict[str, Any]]) -> MockConfigEntry:
    hass.config.latitude, hass.config.longitude, hass.config.radius = HOME_LAT, HOME_LON, 100
    hass_storage = hass.data["hass_storage_for_test"]
    hass_storage[KEY] = {
        "version": STORAGE_VERSION,
        "minor_version": 1,
        "key": KEY,
        "data": {"schema": 3, "persons": persons},
    }
    entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id=ENTRY_ID,
        title="Home Return Predictor",
        unique_id=DOMAIN,
        data={CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: "zone.home"},
        options={},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    return entry


@pytest.fixture
def stored(hass: HomeAssistant, hass_storage: dict[str, Any], setup_home: None) -> None:
    hass.data["hass_storage_for_test"] = hass_storage
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    hass.states.async_set(BOB, "home", person_attrs("Bob"))


async def test_a_slow_replay_does_not_hold_up_the_others(hass: HomeAssistant, stored: None) -> None:
    """I1: while Alice's window is replayed, Bob and the house keep updating."""
    started, release = threading.Event(), threading.Event()
    real = model_module.run_rescore

    def slow(job):  # type: ignore[no-untyped-def]
        started.set()
        release.wait(timeout=10)
        return real(job)

    # plain functions: a Mock would run inline (the test harness's executor shortcut)
    with patch("custom_components.home_return_predictor.coordinator.run_rescore", new=slow):
        entry = await _setup(hass, {ALICE: _stale_block(1)})
        coordinator = entry.runtime_data
        for _ in range(200):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()  # Alice's replay is running (and held)
        t0 = time.monotonic()
        await coordinator.async_refresh()
        refresh = time.monotonic() - t0
        bob = coordinator.persons[BOB]
        t0 = time.monotonic()
        await coordinator._async_observe(  # noqa: SLF001
            bob, PresenceTransition(dt_util.utcnow(), False), False
        )
        observe = time.monotonic() - t0
        release.set()
        await hass.async_block_till_done(wait_background_tasks=True)
    assert refresh < 0.5 and observe < 0.5, (refresh, observe)
    assert not coordinator.persons[ALICE].model.needs_rescore()


async def test_replay_skips_while_unloading_and_survives_a_failure(
    hass: HomeAssistant, stored: None, caplog: pytest.LogCaptureFixture
) -> None:
    """M1: no save or refresh while unloading; one failing person does not stop the rest."""
    entry = await _setup(hass, {ALICE: _stale_block(1), BOB: _stale_block(2)})
    await hass.async_block_till_done(wait_background_tasks=True)
    coordinator = entry.runtime_data
    for pid in (ALICE, BOB):
        model = coordinator.persons[pid].model
        model._records = {}  # noqa: SLF001  # stale again
        assert model.needs_rescore()
    real = model_module.run_rescore
    calls: list[str] = []

    def failing_for_alice(job):  # type: ignore[no-untyped-def]
        calls.append("run")
        if len(calls) == 1:
            raise ValueError("boom")
        return real(job)

    with (
        patch(
            "custom_components.home_return_predictor.coordinator.run_rescore",
            new=failing_for_alice,
        ),
        caplog.at_level(logging.WARNING),
    ):
        await coordinator._async_rescore_stored([ALICE, BOB])  # noqa: SLF001
    assert "boom" in caplog.text
    assert coordinator.persons[ALICE].model.needs_rescore()  # left stale
    assert not coordinator.persons[BOB].model.needs_rescore()

    coordinator._unloading = True  # noqa: SLF001
    with (
        patch.object(coordinator, "_schedule_save") as save,
        patch.object(coordinator, "async_request_refresh") as refresh,
        patch("custom_components.home_return_predictor.coordinator.run_rescore") as run,
    ):
        await coordinator._async_rescore_stored([ALICE])  # noqa: SLF001
    run.assert_not_called()
    save.assert_not_called()
    refresh.assert_not_called()
    coordinator._unloading = False  # noqa: SLF001


async def test_an_upgrade_unloaded_during_the_replay_warms_up_after_the_reload(
    hass: HomeAssistant, stored: None
) -> None:
    """N1: a 0.5.0 store (no learnt weights) saved before its replay was applied still
    warms its weights up at the next setup."""
    block = _stale_block(1)
    del block["ensemble"]
    started, release = threading.Event(), threading.Event()
    real = model_module.run_rescore

    def held(job):  # type: ignore[no-untyped-def]
        started.set()
        release.wait(timeout=30)
        return real(job)

    with patch("custom_components.home_return_predictor.coordinator.run_rescore", new=held):
        entry = await _setup(hass, {ALICE: block})
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        unload = hass.async_create_task(hass.config_entries.async_unload(entry.entry_id))
        for _ in range(500):  # the unload saves while the replay is still held
            if entry.runtime_data._unloading:  # noqa: SLF001
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        release.set()
        assert await unload
        await hass.async_block_till_done(wait_background_tasks=True)
    saved = hass.data["hass_storage_for_test"][KEY]["data"]["persons"][ALICE]
    assert "ensemble" not in saved  # the warm-up is still owed

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    model = entry.runtime_data.persons[ALICE].model
    assert not model.needs_rescore()
    assert model.weights != [1.0 / 9] * 9  # learnt from the stored past


async def test_a_second_replay_request_waits_and_is_not_run_twice(
    hass: HomeAssistant, stored: None
) -> None:
    """M-b: the setup replay and a retrain of the same person do not both replay."""
    started, release = threading.Event(), threading.Event()
    real = model_module.run_rescore
    runs: list[bool] = []

    def held(job):  # type: ignore[no-untyped-def]
        runs.append(job.full)
        started.set()
        release.wait(timeout=30)
        return real(job)

    with patch("custom_components.home_return_predictor.coordinator.run_rescore", new=held):
        entry = await _setup(hass, {ALICE: _stale_block(1)})
        coordinator = entry.runtime_data
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        runtime = coordinator.persons[ALICE]
        second = hass.async_create_task(coordinator._async_rescore(runtime))  # noqa: SLF001
        await asyncio.sleep(0.2)
        assert len(runs) == 1  # waiting, not replaying alongside
        release.set()
        await second
        await hass.async_block_till_done(wait_background_tasks=True)
        assert len(runs) == 1  # the first one did it: nothing left to replay
        assert not runtime.model.needs_rescore()
        # a full replay asked for meanwhile is owed and done once, after the first
        release.clear()
        started.clear()
        runtime.model._records = {}  # noqa: SLF001
        first = hass.async_create_task(coordinator._async_rescore(runtime))  # noqa: SLF001
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        full = hass.async_create_task(coordinator._async_rescore(runtime, full=True))  # noqa: SLF001
        await asyncio.sleep(0.2)
        release.set()
        await first
        await full
    assert runs[1:] == [False, True]
    assert not runtime.model.needs_rescore()

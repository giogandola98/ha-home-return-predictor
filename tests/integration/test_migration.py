"""Store migration v1 (schema 1) -> major 2 (schema v3) through a real setup."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.const import (
    CONF_HOME_ZONE,
    CONF_PERSONS,
    DOMAIN,
    STORAGE_VERSION,
)
from custom_components.home_return_predictor.diagnostics import (
    async_get_config_entry_diagnostics,
)

from .conftest import HOME_LAT, HOME_LON, person_attrs

FIXTURE = Path(__file__).resolve().parents[1] / "model" / "fixtures" / "state_v1.json"
ENTRY_ID = "fixture_entry"
KEY = f"{DOMAIN}.{ENTRY_ID}"
A, B = "person.a", "person.b"  # person.b is stored but no longer configured
AWAY_LAT = HOME_LAT + 0.2


@pytest.fixture
def v1_bytes() -> bytes:
    return FIXTURE.read_bytes()


@pytest.fixture
async def v1_on_disk(
    hass: HomeAssistant, tmp_path: Path, hass_storage: dict[str, Any], v1_bytes: bytes
) -> Path:
    """The v1 store file on disk; the test harness's Store loads the same document."""
    await hass.config.async_set_time_zone("Europe/Rome")
    hass.config.config_dir = str(tmp_path)
    path = tmp_path / ".storage" / KEY
    path.parent.mkdir(parents=True)
    path.write_bytes(v1_bytes)
    hass_storage[KEY] = json.loads(v1_bytes)
    return path


@pytest.fixture
def v1_left_at(v1_bytes: bytes) -> datetime:
    data = json.loads(v1_bytes)["data"]["persons"][A]
    assert data["is_home"] is False
    return datetime.fromisoformat(data["left_at"])


async def _setup(hass: HomeAssistant) -> MockConfigEntry:
    hass.config.latitude = HOME_LAT
    hass.config.longitude = HOME_LON
    hass.config.radius = 100
    assert await async_setup_component(hass, "zone", {})
    await hass.async_block_till_done()
    entry = MockConfigEntry(
        domain=DOMAIN,
        entry_id=ENTRY_ID,
        title="Home Return Predictor",
        unique_id=DOMAIN,
        data={CONF_PERSONS: [A], CONF_HOME_ZONE: "zone.home"},
        options={},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def _set(hass: HomeAssistant, home: bool) -> None:
    lat = HOME_LAT if home else AWAY_LAT
    hass.states.async_set(A, "home" if home else "not_home", person_attrs("A", lat, HOME_LON))
    await hass.async_block_till_done()


def _a_columns(hass_storage: dict[str, Any]) -> dict[str, Any]:
    return hass_storage[KEY]["data"]["persons"][A]["episodes"]


async def test_v1_store_migrates_with_backup_and_absence_in_progress_closes_once(
    hass: HomeAssistant,
    v1_on_disk: Path,
    v1_bytes: bytes,
    v1_left_at: datetime,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    freezer.move_to(v1_left_at + timedelta(hours=1))
    hass.states.async_set(A, "not_home", person_attrs("A", AWAY_LAT, HOME_LON))
    entry = await _setup(hass)
    coordinator = entry.runtime_data

    # backup: byte-identical sibling of the store file
    backup = v1_on_disk.with_name(v1_on_disk.name + ".v1.bak")
    assert backup.read_bytes() == v1_bytes
    # the store is major version 2, the document schema v3
    assert STORAGE_VERSION == 2
    assert coordinator.storage._store.version == 2
    saved = hass_storage[KEY]
    assert saved["version"] == 2
    assert saved["data"]["schema"] == 3
    assert set(saved["data"]["persons"]) == {A, B}  # unconfigured person migrated
    assert "model" not in saved["data"]["persons"][A]
    migrated = len(_a_columns(hass_storage)["l"])
    v1_model = json.loads(v1_bytes)["data"]["persons"][A]["model"]
    assert migrated == len(v1_model["episodes"]) + len(v1_model["trips"])

    await coordinator.async_wait_rescore()  # replay after setup, refreshed
    await hass.async_block_till_done()
    runtime = coordinator.persons[A]
    assert runtime.is_home is False and runtime.left_at == v1_left_at
    assert runtime.model.episode_counts()["e"] == len(v1_model["episodes"])
    assert runtime.model.away_since == v1_left_at.replace(microsecond=0)  # whole seconds
    assert runtime.model.maturity(0.6).scored_absences > 0  # A13: maturity defined

    # comes home: the absence that started before the upgrade closes
    freezer.tick(timedelta(hours=2))
    await _set(hass, home=True)
    await coordinator.async_refresh()
    await coordinator.storage.async_save(coordinator._store_data())
    # saved mid-blip: the arrival waits for the home-blip rule, nothing closed yet
    assert len(_a_columns(hass_storage)["l"]) == migrated
    assert hass_storage[KEY]["data"]["persons"][A]["absence"]["arrival"] is not None

    # home blip: leaves again after 2 minutes, back for good later
    freezer.tick(timedelta(minutes=2))
    await _set(hass, home=False)
    freezer.tick(timedelta(hours=1))
    await _set(hass, home=True)
    freezer.tick(timedelta(minutes=10))
    await coordinator.async_refresh()
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    cols = _a_columns(hass_storage)
    start = int(v1_left_at.timestamp())
    assert len(cols["l"]) == migrated + 1
    i = cols["l"].index(start)
    assert cols["l"].count(start) == 1
    back = v1_left_at + timedelta(hours=4, minutes=2)
    assert cols["r"][i] == int(back.timestamp())
    assert cols["k"][i] == "e" and cols["src"][i] == "l"
    assert cols["src"].count("m") == migrated
    persons = hass_storage[KEY]["data"]["persons"]
    assert persons[B]["mode"] == "live" and len(persons[B]["episodes"]["l"]) > 0


async def test_existing_backup_is_not_overwritten_a_numbered_one_is_written(
    hass: HomeAssistant,
    v1_on_disk: Path,
    v1_bytes: bytes,
    hass_storage: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Phase 2 review (M5): a second upgrade backs up to ``.v1.bak.2`` (was: skipped)."""
    backup = v1_on_disk.with_name(v1_on_disk.name + ".v1.bak")
    backup.write_bytes(b"earlier backup")
    hass.states.async_set(A, "home", person_attrs("A"))
    with caplog.at_level(logging.INFO):
        await _setup(hass)
    assert backup.read_bytes() == b"earlier backup"
    second = v1_on_disk.with_name(v1_on_disk.name + ".v1.bak.2")
    assert second.read_bytes() == v1_bytes
    assert str(second) in caplog.text
    assert hass_storage[KEY]["version"] == 2


async def test_failed_backup_logs_and_still_migrates(
    hass: HomeAssistant,
    v1_on_disk: Path,
    hass_storage: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    hass.states.async_set(A, "home", person_attrs("A"))
    with (
        caplog.at_level(logging.WARNING),
        patch(
            "custom_components.home_return_predictor.storage._write_backup",
            side_effect=OSError("disk full"),
        ),
    ):
        entry = await _setup(hass)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any(
        "disk full" in r.getMessage() and "not be possible" in r.getMessage() for r in errors
    )
    assert not v1_on_disk.with_name(v1_on_disk.name + ".v1.bak").exists()
    assert hass_storage[KEY]["version"] == 2
    assert hass_storage[KEY]["data"]["schema"] == 3
    assert entry.runtime_data.persons[A].model.episode_counts()["e"] > 0


async def test_migration_warns_about_the_dropped_log(
    hass: HomeAssistant, v1_on_disk: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hass.states.async_set(A, "home", person_attrs("A"))
    with caplog.at_level(logging.WARNING):
        await _setup(hass)
    assert "dropped 3000 prediction log entries" in caplog.text


async def test_v3_store_is_not_migrated_again(
    hass: HomeAssistant, tmp_path: Path, hass_storage: dict[str, Any]
) -> None:
    hass.config.config_dir = str(tmp_path)
    hass_storage[KEY] = {
        "version": 2,
        "minor_version": 1,
        "key": KEY,
        "data": {
            "schema": 3,
            "persons": {
                A: {
                    "mode": "live",
                    "presence": {"is_home": True, "left_at": None, "event_left_at": None},
                    "bootstrapped": True,
                    "episodes": {"v": 1, "l": [], "r": [], "k": "", "dt": "", "src": ""},
                }
            },
        },
    }
    hass.states.async_set(A, "home", person_attrs("A"))
    entry = await _setup(hass)
    assert entry.runtime_data.persons[A].mode == "live"
    assert not (tmp_path / ".storage" / f"{KEY}.v1.bak").exists()


async def test_migrated_person_warms_gps_counts_from_the_recorder_without_retrain(
    hass: HomeAssistant,
    v1_on_disk: Path,
    v1_left_at: datetime,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    """D2 drops the v0.4 counts; setup bootstraps the person (bootstrapped stays true)
    and the recorder fixes warm the fresh counts (spec §4.3 step 4)."""
    from custom_components.home_return_predictor.hrp_core.synthetic import (
        fixed_schedule_person,
    )

    timeline = fixed_schedule_person(days=110, seed=3)  # the fixture's person.a
    recorded = (
        [t for t in timeline.transitions if t.ts < v1_left_at],
        [f for f in timeline.fixes if f.ts < v1_left_at],
    )
    assert recorded[1]
    freezer.move_to(v1_left_at + timedelta(hours=1))
    hass.states.async_set(A, "not_home", person_attrs("A", AWAY_LAT, HOME_LON))
    with patch(
        "custom_components.home_return_predictor.coordinator.async_load_person_history",
        return_value=recorded,
    ) as history:
        entry = await _setup(hass)
        await hass.async_block_till_done()
        # the cells are fitted with the bootstrap's background replay (off the lock)
        await entry.runtime_data.async_wait_rescore()
    history.assert_called()  # bootstrap queued at setup, no retrain service call
    model = entry.runtime_data.persons[A].model
    assert model.gps.has_observations()
    assert not model.gps_warm_pending
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    gps = hass_storage[KEY]["data"]["persons"][A]["gps"]
    assert gps["warm"] is False and gps["cells"] and "lr" not in gps


async def test_unreadable_episodes_are_kept_in_quarantine_across_saves(
    hass: HomeAssistant, hass_storage: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    raw = {
        "mode": "live",
        "presence": {"is_home": True, "left_at": None, "event_left_at": None},
        "bootstrapped": True,
        "episodes": {"v": 1, "l": [1, 2], "r": [3], "k": "e", "dt": "w", "src": "l"},
    }
    hass_storage[KEY] = {
        "version": STORAGE_VERSION,
        "minor_version": 1,
        "key": KEY,
        "data": {"schema": 3, "persons": {A: raw}},
    }
    hass.states.async_set(A, "home", person_attrs("A"))
    with caplog.at_level(logging.ERROR):
        entry = await _setup(hass)
    assert "unreadable" in caplog.text
    assert entry.runtime_data.persons[A].model.episode_counts() == {"e": 0, "t": 0, "x": 0}
    await entry.runtime_data.storage.async_save(entry.runtime_data._store_data())
    data = hass_storage[KEY]["data"]
    assert data["quarantine"][A] == [raw]
    assert data["persons"][A]["episodes"]["l"] == []  # the person starts over
    # a restart keeps the quarantined block (and does not add the fresh one)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    await entry.runtime_data.storage.async_save(entry.runtime_data._store_data())
    assert hass_storage[KEY]["data"]["quarantine"][A] == [raw]


async def test_malformed_gps_block_does_not_fail_the_setup(
    hass: HomeAssistant, v1_on_disk: Path, hass_storage: dict[str, Any]
) -> None:
    """An AttributeError while reading the counts used to fail the entry setup (0.5.0);
    malformed cells must not fail it either."""

    hass.states.async_set(A, "home", person_attrs("A"))
    entry = await _setup(hass)
    episodes = entry.runtime_data.persons[A].model.episode_counts()
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    person = hass_storage[KEY]["data"]["persons"][A]
    person["gps"] = {
        "lr": {"returned": ["approach"]},
        "cells": {"approach_near": {"z": "x", "o": [1]}, "still_far": [1]},
        "pending": [["x", "approach_near", "y", 1.0]],
        "h": 90.0,
        "warm": False,
    }
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    model = entry.runtime_data.persons[A].model
    assert model.episode_counts() == episodes
    assert "quarantine" not in hass_storage[KEY]["data"]


@pytest.mark.parametrize("raw", [["not", "a", "dict"], "garbage", 42])
async def test_non_dict_person_block_is_quarantined(
    hass: HomeAssistant, hass_storage: dict[str, Any], caplog: pytest.LogCaptureFixture, raw: Any
) -> None:
    """Phase 2 follow-up (d): a stored person block that is not a dict is kept under
    ``quarantine`` instead of being silently replaced by an empty person."""
    hass_storage[KEY] = {
        "version": STORAGE_VERSION,
        "minor_version": 1,
        "key": KEY,
        "data": {"schema": 3, "persons": {A: raw}},
    }
    hass.states.async_set(A, "home", person_attrs("A"))
    with caplog.at_level(logging.ERROR):
        entry = await _setup(hass)
    assert "unreadable" in caplog.text
    assert entry.runtime_data.persons[A].model.episode_counts() == {"e": 0, "t": 0, "x": 0}
    await entry.runtime_data.storage.async_save(entry.runtime_data._store_data())
    data = hass_storage[KEY]["data"]
    assert data["quarantine"][A] == [raw]
    assert isinstance(data["persons"][A], dict)


async def test_first_start_rescore_runs_after_setup_in_the_background(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """M2: the replay of the maturity window (seconds at 2000 episodes) does not hold up
    the setup; the entities show the loaded state meanwhile, then the rebuilt one."""
    from custom_components.home_return_predictor.hrp_core.base import ModelConfig
    from custom_components.home_return_predictor.hrp_core.model import PersonModel
    from custom_components.home_return_predictor.hrp_core.synthetic import (
        DEFAULT_TZ,
        fixed_schedule_person,
        replay_online,
    )

    model = PersonModel(ModelConfig(timezone=DEFAULT_TZ))
    for _ in replay_online(model, fixed_schedule_person(days=30, seed=2)):
        pass
    block = model.to_dict()
    del block["scores"]  # e.g. a store whose records must be replayed
    block.update(
        mode="auto",
        presence={"is_home": True, "left_at": None, "event_left_at": None},
        bootstrapped=True,
    )
    hass_storage[KEY] = {
        "version": STORAGE_VERSION,
        "minor_version": 1,
        "key": KEY,
        "data": {"schema": 3, "persons": {A: block}},
    }
    hass.states.async_set(A, "home", person_attrs("A"))
    import time

    from homeassistant.config_entries import ConfigEntryState

    from custom_components.home_return_predictor.hrp_core import model as model_module

    seen: list[tuple[bool, bool]] = []  # (setup finished meanwhile, records still stale)
    real = model_module.run_rescore

    def slow(job):  # type: ignore[no-untyped-def]
        """Hold the replay until the entry is loaded: a replay inside the setup would
        wait here for the whole (generous) timeout."""
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if hass.config_entries.async_entries(DOMAIN)[0].state is ConfigEntryState.LOADED:
                break
            time.sleep(0.01)
        loaded = hass.config_entries.async_entries(DOMAIN)[0].state is ConfigEntryState.LOADED
        seen.append((loaded, entry_model().needs_rescore()))
        return real(job)

    def entry_model() -> PersonModel:
        return hass.config_entries.async_entries(DOMAIN)[0].runtime_data.persons[A].model

    # a plain function (a Mock would run inline: the test harness's executor shortcut)
    with patch("custom_components.home_return_predictor.coordinator.run_rescore", new=slow):
        entry = await _setup(hass)
        await entry.runtime_data.async_wait_rescore()
        await hass.async_block_till_done()
    assert seen == [(True, True)]  # once, after the setup, on the loaded state
    loaded = entry.runtime_data.persons[A].model
    assert not loaded.needs_rescore()
    assert loaded.maturity(0.6).scored_absences > 0
    assert entry.runtime_data.data.persons[A].maturity.scored_absences > 0  # refreshed


# ------------------------------------------------------- Task 18 fix round 1 (I2)
async def test_diagnostics_migration_log(
    hass: HomeAssistant, v1_on_disk: Path, hass_storage: dict[str, Any]
) -> None:
    """The migration log of the diagnostics: store version from/to, the backup, the
    warnings, the config entry migration 1 -> 2; after a restart only what is still
    true (version, backup on disk, entry migrated) remains."""
    hass.states.async_set(A, "home", person_attrs("A"))
    entry = await _setup(hass)
    log = (await async_get_config_entry_diagnostics(hass, entry))["migration"]
    store = log["store"]
    assert store["version"] == STORAGE_VERSION and store["schema"] == 3
    assert store["migrated_this_start"] is True
    assert store["from_version"] == 1 and store["to_version"] == STORAGE_VERSION
    assert store["backup_present"] is True and store["backups"] == 1
    assert any("prediction log" in w for w in store["warnings"])
    assert log["config_entry"] == {
        "version": 2,
        "minor_version": 1,
        "v1_to_v2_done": True,
        "migrated_this_start": True,
    }
    assert log["quarantined_persons"] == 0

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    log = (await async_get_config_entry_diagnostics(hass, entry))["migration"]
    assert log["store"]["migrated_this_start"] is False
    assert log["store"]["from_version"] is None and log["store"]["warnings"] == []
    assert log["store"]["backup_present"] is True


async def test_an_unreadable_stored_person_raises_a_repair_issue(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    """Spec §4.3 step 5: a quarantined person raises a dismissible repair issue."""
    hass_storage[KEY] = {
        "version": STORAGE_VERSION,
        "minor_version": 1,
        "key": KEY,
        "data": {"schema": 3, "persons": {A: "garbage"}},
    }
    hass.states.async_set(A, "home", person_attrs("A"))
    entry = await _setup(hass)
    issues = [
        i
        for (domain, _), i in ir.async_get(hass).issues.items()
        if domain == DOMAIN and i.translation_key == "stored_person_unreadable"
    ]
    assert len(issues) == 1
    issue = issues[0]
    assert issue.is_fixable is False and issue.severity == ir.IssueSeverity.WARNING
    assert issue.translation_placeholders == {"person": "A", "entity_id": A}
    assert issue.issue_id.startswith(f"{entry.entry_id}_")
    log = (await async_get_config_entry_diagnostics(hass, entry))["migration"]
    assert log["quarantined_persons"] == 1
    # deleting the entry removes it
    assert await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert not [i for (d, _), i in ir.async_get(hass).issues.items() if d == DOMAIN]

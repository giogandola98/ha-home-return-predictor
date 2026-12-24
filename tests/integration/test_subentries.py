"""Config entry v1 -> v2 (one subentry per person) and live person changes (spec §4.10).

``fixtures/registry_0_8_0.json`` is the device and entity registry 0.8.0 itself wrote
for a v1 entry with two synthetic persons (one entity renamed, one disabled by the
user); ``scripts/make_registry_fixture.py`` regenerates it from a 0.8.0 checkout.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from awesomeversion import AwesomeVersion
from freezegun.api import FrozenDateTimeFactory
from homeassistant.config_entries import ConfigEntryState, ConfigSubentry
from homeassistant.const import __version__ as HA_VERSION
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.homeward.const import (
    CONF_ARRIVAL_QUANTILE,
    CONF_DAY_TYPE_CALENDARS,
    CONF_DAY_TYPE_SENSORS,
    CONF_ENABLE_CHALLENGER,
    CONF_GPS,
    CONF_HALF_LIFE_DAYS,
    CONF_HOLIDAY_CALENDAR,
    CONF_HOME_ZONE,
    CONF_HORIZON_MINUTES,
    CONF_PERSON,
    CONF_PERSONS,
    CONF_RETURN_THRESHOLD,
    CONF_TRIP_HOURS,
    DOMAIN,
    GPS_AUTO,
    GPS_OFF,
    SUBENTRY_PERSON,
)

from .conftest import ALICE, BOB, HOME_LAT, HOME_LON, person_attrs
from .registry_dump import diff, dump_registries

FIXTURE = Path(__file__).parent / "fixtures" / "registry_0_8_0.json"
CAROL = "person.carol"
# The fixture's device fields (``composite_device_id``, a singular
# ``config_subentry_id``) are those of Home Assistant 2026.10; the CI job on the
# minimum version (2026.1) checks the migration without the field-by-field dump.
REGISTRY_FIXTURE_FORMAT = AwesomeVersion(HA_VERSION) >= AwesomeVersion("2026.10.0")


def _seed_registries(
    hass: HomeAssistant, entry: MockConfigEntry, dump: dict[str, Any] | None = None
) -> None:
    """The registries as 0.8.0 left them for ``entry`` (from the frozen fixture)."""
    dump = dump or json.loads(FIXTURE.read_text())
    dev_reg, ent_reg = dr.async_get(hass), er.async_get(hass)

    def real(value: Any) -> Any:
        return value.replace("<ENTRY>", entry.entry_id) if isinstance(value, str) else value

    devices = {}
    for device in dump["devices"]:
        identifiers = {(d, real(i)) for d, i in device["identifiers"]}
        created = dev_reg.async_get_or_create(
            config_entry_id=entry.entry_id,
            identifiers=identifiers,
            name=device["name"],
            manufacturer=device["manufacturer"],
            entry_type=dr.DeviceEntryType(device["entry_type"]),
        )
        devices[json.dumps(device["identifiers"])] = created.id
    for entity in dump["entities"]:
        created = ent_reg.async_get_or_create(
            entity["domain"],
            entity["platform"],
            real(entity["unique_id"]),
            config_entry=entry,
            device_id=devices[json.dumps(entity["device"])],
            suggested_object_id=entity["entity_id"].split(".", 1)[1],
            has_entity_name=entity["has_entity_name"],
            translation_key=entity["translation_key"],
            original_name=entity["original_name"],
            original_device_class=entity["original_device_class"],
            original_icon=entity["original_icon"],
            entity_category=er.EntityCategory(entity["entity_category"])
            if entity["entity_category"]
            else None,
            capabilities=entity["capabilities"],
            supported_features=entity["supported_features"],
            unit_of_measurement=entity["unit_of_measurement"],
            disabled_by=er.RegistryEntryDisabler(entity["disabled_by"])
            if entity["disabled_by"]
            else None,
        )
        assert created.entity_id == entity["entity_id"]
        if entity["name"]:
            ent_reg.async_update_entity(created.entity_id, name=entity["name"])
        for domain, options in entity["options"].items():
            ent_reg.async_update_entity_options(created.entity_id, domain, options)


def _v1_entry(hass: HomeAssistant, options: dict | None = None) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Homeward",
        unique_id=DOMAIN,
        version=1,
        data={CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: "zone.home"},
        options=options or {},
    )
    entry.add_to_hass(hass)
    return entry


def _persons(entry: MockConfigEntry) -> dict[str, ConfigSubentry]:
    return {
        s.data[CONF_PERSON]: s
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_PERSON
    }


async def test_v1_entry_migrates_to_subentries_with_identical_registries(
    hass: HomeAssistant, setup_home: None
) -> None:
    """Two persons become two subentries; every device and entity (unique IDs, entity
    IDs, user changes) is exactly as 0.8.0 left it. Before Home Assistant 2026.10 the
    registry dump has other fields: only the registry IDs are compared."""
    entry = _v1_entry(hass)
    _seed_registries(hass, entry)
    expected = json.loads(FIXTURE.read_text())
    seeded = dump_registries(hass, entry.entry_id)
    if REGISTRY_FIXTURE_FORMAT:
        assert seeded == expected, diff(seeded, expected)  # the seeding is faithful
    ids_before = _registry_ids(hass, entry)

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert entry.version == 2
    assert entry.unique_id == "zone.home"
    assert dict(entry.data) == {CONF_HOME_ZONE: "zone.home"}
    persons = _persons(entry)
    assert set(persons) == {ALICE, BOB}
    for pid, sub in persons.items():
        assert sub.unique_id == pid
        assert sub.data[CONF_GPS] == GPS_AUTO
    assert persons[ALICE].title == "Alice"
    assert entry.runtime_data.person_ids == [ALICE, BOB]
    after = dump_registries(hass, entry.entry_id)
    # 0.10.0 adds sensor.<p>_arrival; every entity 0.8.0 had is exactly as it was
    added = [
        e
        for e in after["entities"]
        if e["entity_id"] in ("sensor.alice_arrival", "sensor.bob_arrival")
    ]
    assert sorted(e["entity_id"] for e in added) == ["sensor.alice_arrival", "sensor.bob_arrival"]
    after["entities"] = [e for e in after["entities"] if e not in added]
    if REGISTRY_FIXTURE_FORMAT:
        assert after == expected, diff(after, expected)
    # the registry IDs too: device triggers and automations reference them
    ids_after = _registry_ids(hass, entry)
    assert ids_after["devices"] == ids_before["devices"]
    assert {
        k: v for k, v in ids_after["entities"].items() if k not in [e["entity_id"] for e in added]
    } == ids_before["entities"]
    assert hass.states.get("sensor.alice_return_probability") is not None


def _registry_ids(hass: HomeAssistant, entry: MockConfigEntry) -> dict[str, dict[str, Any]]:
    """Device ID per identifier set, and (registry ID, device ID) per entity ID."""
    devices = dr.async_entries_for_config_entry(dr.async_get(hass), entry.entry_id)
    entities = er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
    return {
        "devices": {json.dumps(sorted(d.identifiers)): d.id for d in devices},
        "entities": {e.entity_id: (e.id, e.device_id) for e in entities},
    }


@pytest.mark.parametrize(
    "persons",
    [
        "person.alice",  # a string, not a list: no person kept
        [ALICE, "person.", "sensor.alice", 7, None, "Person.Bob", BOB, ALICE],
    ],
)
async def test_migration_skips_a_malformed_person_list(
    hass: HomeAssistant, setup_home: None, persons: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """Phase 5 review M6: the one-way migration keeps only a list of valid
    ``person.*`` entity IDs, logs the items it skips, and the entry loads."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Homeward",
        unique_id=DOMAIN,
        version=1,
        data={CONF_PERSONS: persons, CONF_HOME_ZONE: "zone.home"},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    assert entry.version == 2
    if isinstance(persons, list):
        assert list(_persons(entry)) == [ALICE, BOB]
        assert caplog.text.count("skipped") == 1
        assert "5 invalid person entries skipped" in caplog.text
    else:
        assert _persons(entry) == {}
        assert "not a list" in caplog.text


async def test_migration_ignores_retired_options(hass: HomeAssistant, setup_home: None) -> None:
    """0.5.0-style options: ``half_life_days`` is dropped (D6), the 0.7.0 holiday
    calendar becomes the first day-type calendar, the person list in the options wins
    over the data's, and the other options are kept."""
    entry = _v1_entry(
        hass,
        {
            CONF_PERSONS: [BOB],
            CONF_HALF_LIFE_DAYS: 14,
            CONF_HOLIDAY_CALENDAR: "calendar.leave",
            CONF_RETURN_THRESHOLD: 0.5,
            CONF_HORIZON_MINUTES: 60,
            CONF_ENABLE_CHALLENGER: True,
        },
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert entry.version == 2
    assert dict(entry.options) == {
        CONF_RETURN_THRESHOLD: 0.5,
        CONF_HORIZON_MINUTES: 60,
        CONF_ENABLE_CHALLENGER: True,
        CONF_DAY_TYPE_CALENDARS: ["calendar.leave"],
    }
    assert set(_persons(entry)) == {BOB}
    coordinator = entry.runtime_data
    assert coordinator.person_ids == [BOB]
    assert coordinator.day_type_calendars == ["calendar.leave"]
    assert coordinator.model_config.horizon_minutes == 60
    assert coordinator.model_config.short_memory_half_life_days == 30.0


async def test_migration_keeps_existing_day_type_calendars(
    hass: HomeAssistant, setup_home: None
) -> None:
    """A 0.8.0 list of calendars is kept; its rollback copy is dropped."""
    entry = _v1_entry(
        hass,
        {
            CONF_DAY_TYPE_CALENDARS: ["calendar.a", "calendar.b"],
            CONF_HOLIDAY_CALENDAR: "calendar.a",
        },
    )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert dict(entry.options) == {CONF_DAY_TYPE_CALENDARS: ["calendar.a", "calendar.b"]}


async def test_adding_a_person_keeps_the_others_models(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """A third person is added live: the first two models are the same objects, the
    entry does not reload, and the new person's entities appear."""
    coordinator = loaded_entry.runtime_data
    models = {pid: coordinator.persons[pid].model for pid in (ALICE, BOB)}
    hass.states.async_set(CAROL, "home", person_attrs("Carol"))

    hass.config_entries.async_add_subentry(
        loaded_entry,
        ConfigSubentry(
            data={CONF_PERSON: CAROL, CONF_GPS: GPS_AUTO},
            subentry_type=SUBENTRY_PERSON,
            title="Carol",
            unique_id=CAROL,
        ),
    )
    await hass.async_block_till_done()
    await coordinator.async_wait_rescore()

    assert loaded_entry.runtime_data is coordinator  # no reload
    assert coordinator.person_ids == [ALICE, BOB, CAROL]
    for pid, model in models.items():
        assert coordinator.persons[pid].model is model
    assert hass.states.get("sensor.carol_return_probability") is not None
    assert hass.states.get("select.carol_mode").state == "auto"
    assert set(coordinator.data.persons) == {ALICE, BOB, CAROL}


async def test_removing_a_person_keeps_their_stored_data(
    hass: HomeAssistant,
    loaded_entry: MockConfigEntry,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    """Removing a person's subentry stops their entities, keeps the other model and
    keeps the person's stored episodes: adding them back restores them."""
    coordinator = loaded_entry.runtime_data
    bob_model = coordinator.persons[BOB].model
    await coordinator.async_set_mode(ALICE, "live")
    # one closed absence for Alice
    freezer.tick(timedelta(minutes=1))
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", HOME_LAT + 0.05, HOME_LON))
    await hass.async_block_till_done()
    freezer.tick(timedelta(hours=2))
    hass.states.async_set(ALICE, "home", person_attrs("Alice"))
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=10))  # the stay is confirmed
    await coordinator.async_refresh()
    counts = await coordinator.async_episode_counts(ALICE)
    assert sum(counts.values()) == 1

    subentry = _persons(loaded_entry)[ALICE]
    hass.config_entries.async_remove_subentry(loaded_entry, subentry.subentry_id)
    await hass.async_block_till_done()

    assert loaded_entry.runtime_data is coordinator
    assert coordinator.person_ids == [BOB]
    assert ALICE not in coordinator.persons
    assert coordinator.persons[BOB].model is bob_model
    # as after 0.8.0 dropped a person: the registry entry stays, unavailable (the
    # device can be deleted by the user)
    state = hass.states.get("sensor.alice_return_probability")
    assert state.state == "unavailable"
    assert state.attributes.get("restored") is True
    assert set(coordinator.data.persons) == {BOB}
    assert er.async_get(hass).async_get("sensor.alice_return_probability") is not None
    assert await hass.config_entries.async_unload(loaded_entry.entry_id)  # final write
    stored = hass_storage[f"{DOMAIN}.{loaded_entry.entry_id}"]["data"]["persons"]
    assert stored[ALICE]["mode"] == "live"
    assert len(stored[ALICE]["episodes"]["l"]) == 1
    assert await hass.config_entries.async_setup(loaded_entry.entry_id)
    await hass.async_block_till_done()
    coordinator = loaded_entry.runtime_data
    assert ALICE not in coordinator.persons

    hass.config_entries.async_add_subentry(
        loaded_entry,
        ConfigSubentry(
            data={CONF_PERSON: ALICE, CONF_GPS: GPS_AUTO},
            subentry_type=SUBENTRY_PERSON,
            title="Alice",
            unique_id=ALICE,
        ),
    )
    await hass.async_block_till_done()
    assert coordinator.persons[ALICE].mode == "live"
    assert sum((await coordinator.async_episode_counts(ALICE)).values()) == 1


async def test_person_settings(hass: HomeAssistant, setup_home: None) -> None:
    """GPS off, personal day-type sources and a trip threshold override apply to that
    person only."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Homeward",
        unique_id="zone.home",
        version=2,
        data={CONF_HOME_ZONE: "zone.home"},
        options={CONF_TRIP_HOURS: 48},
        subentries_data=[
            {
                "data": {
                    CONF_PERSON: ALICE,
                    CONF_GPS: GPS_OFF,
                    CONF_DAY_TYPE_SENSORS: ["binary_sensor.alice_workday"],
                    CONF_TRIP_HOURS: 24,
                },
                "subentry_type": SUBENTRY_PERSON,
                "title": "Alice",
                "unique_id": ALICE,
            },
            {
                "data": {CONF_PERSON: BOB, CONF_GPS: GPS_AUTO},
                "subentry_type": SUBENTRY_PERSON,
                "title": "Bob",
                "unique_id": BOB,
            },
        ],
    )
    entry.add_to_hass(hass)
    hass.states.async_set("binary_sensor.alice_workday", "off")
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    coordinator = entry.runtime_data

    assert coordinator.persons[ALICE].model.config.trip_absence_hours == 24
    assert coordinator.persons[BOB].model.config.trip_absence_hours == 48
    assert coordinator.is_rest_day(ALICE) is True  # her workday sensor is off
    assert coordinator.is_rest_day(BOB) is coordinator.is_rest_day(None)

    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", HOME_LAT + 0.05, HOME_LON))
    hass.states.async_set(BOB, "not_home", person_attrs("Bob", HOME_LAT + 0.05, HOME_LON))
    await hass.async_block_till_done()
    hass.states.async_set(ALICE, "not_home", person_attrs("Alice", HOME_LAT + 0.04, HOME_LON))
    hass.states.async_set(BOB, "not_home", person_attrs("Bob", HOME_LAT + 0.04, HOME_LON))
    await hass.async_block_till_done()
    assert not coordinator.persons[ALICE].fixes  # GPS off: no fix is used
    assert coordinator.persons[BOB].fixes


async def test_reconfiguring_a_person_rebuilds_only_that_person(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Changing a person's settings (subentry data) reloads that person only."""
    coordinator = loaded_entry.runtime_data
    bob_model = coordinator.persons[BOB].model
    subentry = _persons(loaded_entry)[ALICE]
    hass.config_entries.async_update_subentry(
        loaded_entry, subentry, data={**subentry.data, CONF_GPS: GPS_OFF, CONF_TRIP_HOURS: 12}
    )
    await hass.async_block_till_done()
    assert loaded_entry.runtime_data is coordinator
    assert coordinator.persons[BOB].model is bob_model
    assert coordinator.persons[ALICE].model.config.trip_absence_hours == 12
    assert coordinator.person_configs[ALICE].gps is False
    assert hass.states.get("sensor.alice_return_probability") is not None


async def test_changed_options_reload_the_entry(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Options (house settings) still reload the whole entry."""
    coordinator = loaded_entry.runtime_data
    hass.config_entries.async_update_entry(
        loaded_entry, options={**loaded_entry.options, CONF_ARRIVAL_QUANTILE: 0.5}
    )
    await hass.async_block_till_done()
    assert loaded_entry.state is ConfigEntryState.LOADED
    assert loaded_entry.runtime_data is not coordinator
    assert loaded_entry.runtime_data.arrival_quantile == 0.5


@pytest.mark.parametrize("version", [3])
async def test_newer_entry_version_is_refused(
    hass: HomeAssistant, setup_home: None, version: int
) -> None:
    """A config entry from a later release does not load (no silent downgrade)."""
    entry = MockConfigEntry(
        domain=DOMAIN, version=version, data={CONF_HOME_ZONE: "zone.home"}, unique_id="zone.home"
    )
    entry.add_to_hass(hass)
    assert not await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.MIGRATION_ERROR


def _v2_entry(hass: HomeAssistant, zone: str, persons: list[str]) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=f"Homeward {zone}",
        unique_id=zone,
        version=2,
        data={CONF_HOME_ZONE: zone},
        subentries_data=[
            {
                "data": {CONF_PERSON: pid, CONF_GPS: GPS_AUTO},
                "subentry_type": SUBENTRY_PERSON,
                "title": pid,
                "unique_id": pid,
            }
            for pid in persons
        ],
    )
    entry.add_to_hass(hass)
    return entry


async def test_two_home_zones(hass: HomeAssistant, setup_home: None) -> None:
    """Two entries (zones) run side by side; the services reach the entry that tracks
    the person; the second house gets its own entity IDs."""
    hass.states.async_set(
        "zone.cottage", "0", {"latitude": HOME_LAT + 1, "longitude": HOME_LON, "radius": 100}
    )
    home = _v2_entry(hass, "zone.home", [ALICE])
    cottage = _v2_entry(hass, "zone.cottage", [BOB])
    assert await hass.config_entries.async_setup(home.entry_id)  # sets up both
    await hass.async_block_till_done()
    assert cottage.state is ConfigEntryState.LOADED
    assert home.runtime_data.person_ids == [ALICE]
    assert cottage.runtime_data.person_ids == [BOB]
    ent_reg = er.async_get(hass)
    house = {
        e.entity_id
        for entry in (home, cottage)
        for e in er.async_entries_for_config_entry(ent_reg, entry.entry_id)
        if e.unique_id.endswith("_house_return_probability")
    }
    assert house == {"sensor.house_return_probability", "sensor.house_return_probability_2"}

    await cottage.runtime_data.async_set_mode(BOB, "live")
    await hass.services.async_call(DOMAIN, "reset", {"person": [BOB]}, blocking=True)
    assert cottage.runtime_data.persons[BOB].mode == "live"  # reset keeps the mode
    with pytest.raises(ServiceValidationError):
        await hass.services.async_call(DOMAIN, "reset", {"person": [CAROL]}, blocking=True)
    response = await hass.services.async_call(
        DOMAIN, "export_diagnostics", {}, blocking=True, return_response=True
    )
    assert len(response["paths"]) == 2

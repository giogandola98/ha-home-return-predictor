"""Config flow, reconfigure, options (two sections) and the person subentry flow."""

from __future__ import annotations

from typing import Any

from homeassistant.config_entries import SOURCE_RECONFIGURE, SOURCE_USER, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.const import (
    CONF_ARRIVAL_QUANTILE,
    CONF_DAY_TYPE_CALENDARS,
    CONF_DAY_TYPE_SENSORS,
    CONF_ENABLE_CHALLENGER,
    CONF_GPS,
    CONF_HALF_LIFE_DAYS,
    CONF_HOME_ZONE,
    CONF_HORIZON_MINUTES,
    CONF_MATURITY_THRESHOLD,
    CONF_PERSON,
    CONF_PERSONS,
    CONF_RETURN_THRESHOLD,
    CONF_SECTION_ADVANCED,
    CONF_SECTION_BASIC,
    CONF_SHORT_MEMORY_HALF_LIFE,
    CONF_TRIP_HOURS,
    CONF_UPDATE_INTERVAL_MINUTES,
    DOMAIN,
    GPS_AUTO,
    GPS_OFF,
    SUBENTRY_PERSON,
)

from .conftest import ALICE, BOB, person_attrs

OFFICE = "zone.office"


def _persons(entry: MockConfigEntry) -> dict[str, Any]:
    return {
        s.data[CONF_PERSON]: s
        for s in entry.subentries.values()
        if s.subentry_type == SUBENTRY_PERSON
    }


def _keys(schema: Any) -> dict[str, Any]:
    return {str(k): v for k, v in schema.schema.items()}


async def _create(hass: HomeAssistant, zone: str, persons: list[str]) -> dict[str, Any]:
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    if result["type"] is not FlowResultType.FORM:
        return result
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_PERSONS: persons, CONF_HOME_ZONE: zone}
    )
    await hass.async_block_till_done()
    return result


async def test_user_flow(hass: HomeAssistant, setup_home: None) -> None:
    """The entry holds the zone (unique ID) and one subentry per chosen person."""
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_PERSONS: [], CONF_HOME_ZONE: "zone.home"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_PERSONS: "no_persons"}

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: "zone.home"}
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    entry = result["result"]
    assert entry.version == 2
    assert entry.unique_id == "zone.home"
    assert dict(entry.data) == {CONF_HOME_ZONE: "zone.home"}
    persons = _persons(entry)
    assert set(persons) == {ALICE, BOB}
    assert persons[ALICE].title == "Alice"
    assert persons[ALICE].unique_id == ALICE
    assert dict(persons[ALICE].data) == {CONF_PERSON: ALICE, CONF_GPS: GPS_AUTO}
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.person_ids == [ALICE, BOB]


async def test_one_entry_per_zone(hass: HomeAssistant, setup_home: None) -> None:
    """A second home zone is a second entry; the same zone twice is refused."""
    first = await _create(hass, "zone.home", [ALICE])
    assert first["type"] is FlowResultType.CREATE_ENTRY
    duplicate = await _create(hass, "zone.home", [BOB])
    assert duplicate["type"] is FlowResultType.ABORT
    assert duplicate["reason"] == "already_configured"
    second = await _create(hass, OFFICE, [BOB])
    assert second["type"] is FlowResultType.CREATE_ENTRY
    assert second["result"].unique_id == OFFICE
    assert len(hass.config_entries.async_entries(DOMAIN)) == 2


async def test_reconfigure_changes_the_zone(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Reconfigure moves the entry to another zone (unique ID too) and reloads it."""
    coordinator = loaded_entry.runtime_data
    result = await loaded_entry.start_reconfigure_flow(hass)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_HOME_ZONE: OFFICE}
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert loaded_entry.data[CONF_HOME_ZONE] == OFFICE
    assert loaded_entry.unique_id == OFFICE
    assert loaded_entry.state is ConfigEntryState.LOADED
    assert loaded_entry.runtime_data is not coordinator
    assert loaded_entry.runtime_data.home_zone_id == OFFICE
    assert set(_persons(loaded_entry)) == {ALICE, BOB}


async def test_reconfigure_refuses_a_zone_of_another_entry(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    other = MockConfigEntry(
        domain=DOMAIN, version=2, unique_id=OFFICE, data={CONF_HOME_ZONE: OFFICE}
    )
    other.add_to_hass(hass)
    result = await loaded_entry.start_reconfigure_flow(hass)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_HOME_ZONE: OFFICE}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"
    assert loaded_entry.data[CONF_HOME_ZONE] == "zone.home"


async def test_options_flow_sections(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Basic and Advanced sections (Advanced collapsed); saved flat; the retired
    half-life is neither shown nor kept; the entry reloads with the new values."""
    hass.config_entries.async_update_entry(
        loaded_entry, options={CONF_HALF_LIFE_DAYS: 14, CONF_ENABLE_CHALLENGER: True}
    )
    await hass.async_block_till_done()
    result = await hass.config_entries.options.async_init(loaded_entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    sections = _keys(result["data_schema"])
    assert set(sections) == {CONF_SECTION_BASIC, CONF_SECTION_ADVANCED}
    assert sections[CONF_SECTION_ADVANCED].options["collapsed"] is True
    assert sections[CONF_SECTION_BASIC].options["collapsed"] is False
    basic = _keys(sections[CONF_SECTION_BASIC].schema)
    advanced = _keys(sections[CONF_SECTION_ADVANCED].schema)
    assert set(basic) == {
        CONF_HORIZON_MINUTES,
        CONF_RETURN_THRESHOLD,
        CONF_ARRIVAL_QUANTILE,
        CONF_DAY_TYPE_CALENDARS,
        CONF_DAY_TYPE_SENSORS,
        "day_type_sensors_inverted",
    }
    assert set(advanced) == {
        CONF_MATURITY_THRESHOLD,
        CONF_TRIP_HOURS,
        CONF_UPDATE_INTERVAL_MINUTES,
        CONF_SHORT_MEMORY_HALF_LIFE,
    }
    # the defaults of spec §4.10 are suggested
    suggested = {
        str(k): k.description["suggested_value"]
        for section in sections.values()
        for k in section.schema.schema
        if k.description and "suggested_value" in k.description
    }
    assert suggested == {
        CONF_HORIZON_MINUTES: 90,
        CONF_RETURN_THRESHOLD: 0.6,
        CONF_ARRIVAL_QUANTILE: 0.25,
        "day_type_sensors_inverted": False,
        CONF_MATURITY_THRESHOLD: 0.7,
        CONF_TRIP_HOURS: 36,
        CONF_UPDATE_INTERVAL_MINUTES: 2,
        CONF_SHORT_MEMORY_HALF_LIFE: 30,
    }

    coordinator = loaded_entry.runtime_data
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_SECTION_BASIC: {
                CONF_HORIZON_MINUTES: 60,
                CONF_RETURN_THRESHOLD: 0.5,
                CONF_ARRIVAL_QUANTILE: 0.3,
                CONF_DAY_TYPE_CALENDARS: ["calendar.leave"],
            },
            CONF_SECTION_ADVANCED: {
                CONF_MATURITY_THRESHOLD: 0.8,
                CONF_TRIP_HOURS: 48,
                CONF_UPDATE_INTERVAL_MINUTES: 5,
                CONF_SHORT_MEMORY_HALF_LIFE: 20,
            },
        },
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert dict(loaded_entry.options) == {
        CONF_HORIZON_MINUTES: 60,
        CONF_RETURN_THRESHOLD: 0.5,
        CONF_ARRIVAL_QUANTILE: 0.3,
        CONF_DAY_TYPE_CALENDARS: ["calendar.leave"],
        CONF_MATURITY_THRESHOLD: 0.8,
        CONF_TRIP_HOURS: 48,
        CONF_UPDATE_INTERVAL_MINUTES: 5,
        CONF_SHORT_MEMORY_HALF_LIFE: 20,
        CONF_ENABLE_CHALLENGER: True,  # retired, kept as stored
    }
    new = loaded_entry.runtime_data
    assert new is not coordinator  # reloaded
    assert new.return_threshold == 0.5
    assert new.maturity_threshold == 0.8
    assert new.model_config.horizon_minutes == 60
    assert new.model_config.trip_absence_hours == 48
    assert new.model_config.short_memory_half_life_days == 20
    assert new.update_interval.total_seconds() == 300
    assert new.day_type_calendars == ["calendar.leave"]


async def test_person_subentry_flow(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Add a person (settings included); the same person twice is refused."""
    hass.states.async_set("person.carol", "home", person_attrs("Carol"))
    result = await hass.config_entries.subentries.async_init(
        (loaded_entry.entry_id, SUBENTRY_PERSON), context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {CONF_PERSON: ALICE, CONF_GPS: GPS_AUTO}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_PERSON: "person_already_configured"}
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_PERSON: "person.carol", CONF_GPS: GPS_OFF, CONF_TRIP_HOURS: 24},
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    carol = _persons(loaded_entry)["person.carol"]
    assert carol.title == "Carol"
    assert carol.unique_id == "person.carol"
    assert dict(carol.data) == {CONF_PERSON: "person.carol", CONF_GPS: GPS_OFF, CONF_TRIP_HOURS: 24}
    assert "person.carol" in loaded_entry.runtime_data.persons


async def test_person_subentry_reconfigure(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """A person's settings change; the person itself is fixed."""
    subentry = _persons(loaded_entry)[ALICE]
    result = await hass.config_entries.subentries.async_init(
        (loaded_entry.entry_id, SUBENTRY_PERSON),
        context={"source": SOURCE_RECONFIGURE, "subentry_id": subentry.subentry_id},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"
    assert CONF_PERSON not in _keys(result["data_schema"])
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {CONF_GPS: GPS_OFF, CONF_DAY_TYPE_SENSORS: ["binary_sensor.alice_workday"]},
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert dict(_persons(loaded_entry)[ALICE].data) == {
        CONF_PERSON: ALICE,
        CONF_GPS: GPS_OFF,
        CONF_DAY_TYPE_SENSORS: ["binary_sensor.alice_workday"],
    }
    assert loaded_entry.runtime_data.person_configs[ALICE].gps is False

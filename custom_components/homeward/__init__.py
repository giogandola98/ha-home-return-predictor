"""Homeward: predicts who is coming home, when, and how sure it is."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigEntry, ConfigEntryState, ConfigSubentry
from homeassistant.const import ATTR_ENTITY_ID, Platform
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    ServiceResponse,
    SupportsResponse,
    valid_entity_id,
)
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.device_registry import DeviceEntry
from homeassistant.helpers.json import ExtendedJSONEncoder
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.typing import ConfigType
from homeassistant.util import dt as dt_util

from .config_flow import person_subentry
from .const import (
    ATTR_END,
    ATTR_PERSON,
    ATTR_START,
    CONF_DAY_TYPE_CALENDARS,
    CONF_HALF_LIFE_DAYS,
    CONF_HOLIDAY_CALENDAR,
    CONF_HOME_ZONE,
    CONF_PERSONS,
    CONFIG_ENTRY_VERSION,
    DEFAULT_HOME_ZONE,
    DOMAIN,
    HOUSE_DEVICE_SLUG,
    MIGRATED_ENTRIES,
    SERVICE_EXCLUDE_ABSENCES,
    SERVICE_EXPORT_DIAGNOSTICS,
    SERVICE_INCLUDE_ABSENCES,
    SERVICE_RESET,
    SERVICE_RETRAIN,
)
from .coordinator import HRPConfigEntry, HRPCoordinator, person_configs
from .diagnostics import async_get_config_entry_diagnostics
from .legacy import async_update_legacy_issues
from .repairs import async_delete_entry_issues

_LOGGER = logging.getLogger(__name__)

PLATFORMS: list[Platform] = [
    Platform.BINARY_SENSOR,
    Platform.DATETIME,
    Platform.SELECT,
    Platform.SENSOR,
]

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

RETRAIN_SCHEMA = vol.Schema({vol.Optional(ATTR_PERSON): cv.entity_ids})
RESET_SCHEMA = vol.Schema({vol.Required(ATTR_PERSON): cv.entity_ids})
RANGE_SCHEMA = vol.Schema(
    {
        vol.Required(ATTR_PERSON): cv.entity_ids,
        vol.Required(ATTR_START): cv.datetime,
        vol.Required(ATTR_END): cv.datetime,
    }
)


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register services (once, independent of config entries).

    Once Home Assistant has started, raise the issues about the old name
    (``home_return_predictor``): entries left to import, files left to remove."""
    async_at_started(hass, async_update_legacy_issues)

    def _entries() -> list[HRPConfigEntry]:
        entries: list[HRPConfigEntry] = hass.config_entries.async_loaded_entries(DOMAIN)
        if not entries:
            raise ServiceValidationError(translation_domain=DOMAIN, translation_key="not_loaded")
        return entries

    def _targets(call: ServiceCall) -> list[tuple[HRPCoordinator, list[str]]]:
        """Per loaded entry (one per home zone), the requested persons it tracks
        (all of them without a ``person`` field); a person nobody tracks is an error."""
        requested: list[str] | None = call.data.get(ATTR_PERSON)
        coordinators = [entry.runtime_data for entry in _entries()]
        for person_id in requested or ():
            if not any(person_id in c.persons for c in coordinators):
                raise ServiceValidationError(
                    translation_domain=DOMAIN,
                    translation_key="unknown_person",
                    translation_placeholders={ATTR_ENTITY_ID: person_id},
                )
        out = []
        for coordinator in coordinators:
            persons = [p for p in requested if p in coordinator.persons] if requested else []
            if not requested:
                persons = list(coordinator.persons)
            if persons:
                out.append((coordinator, persons))
        return out

    async def _retrain(call: ServiceCall) -> None:
        for coordinator, persons in _targets(call):
            await coordinator.async_retrain(persons)

    async def _reset(call: ServiceCall) -> None:
        for coordinator, persons in _targets(call):
            for person_id in persons:
                await coordinator.async_reset(person_id)

    async def _range(call: ServiceCall, include: bool) -> ServiceResponse:
        targets = _targets(call)
        start, end = (dt_util.as_utc(_local(call.data[k])) for k in (ATTR_START, ATTR_END))
        if not start < end:
            raise ServiceValidationError(translation_domain=DOMAIN, translation_key="bad_range")
        changed: dict[str, int] = {}
        for coordinator, persons in targets:
            for person_id, n in (
                await coordinator.async_exclude(persons, start, end, include=include)
            ).items():
                changed[person_id] = changed.get(person_id, 0) + n
        return {"changed": changed}

    async def _exclude(call: ServiceCall) -> ServiceResponse:
        return await _range(call, include=False)

    async def _include(call: ServiceCall) -> ServiceResponse:
        return await _range(call, include=True)

    async def _export(call: ServiceCall) -> ServiceResponse:
        stamp = dt_util.now().strftime("%Y%m%d_%H%M%S")
        paths: list[str] = []
        entries = _entries()
        for i, entry in enumerate(entries):
            data = await async_get_config_entry_diagnostics(hass, entry)
            suffix = "" if i == 0 else f"_{i + 1}"  # one file per home zone
            path = hass.config.path(f"{DOMAIN}_diagnostics_{stamp}{suffix}.json")

            def _write(path: str = path, data: dict[str, Any] = data) -> None:
                Path(path).write_text(
                    json.dumps(data, cls=ExtendedJSONEncoder, indent=2), encoding="utf-8"
                )

            await hass.async_add_executor_job(_write)
            paths.append(path)
        return {"path": paths[0], "paths": paths}

    hass.services.async_register(DOMAIN, SERVICE_RETRAIN, _retrain, schema=RETRAIN_SCHEMA)
    hass.services.async_register(DOMAIN, SERVICE_RESET, _reset, schema=RESET_SCHEMA)
    for name, handler in (
        (SERVICE_EXCLUDE_ABSENCES, _exclude),
        (SERVICE_INCLUDE_ABSENCES, _include),
    ):
        hass.services.async_register(
            DOMAIN,
            name,
            handler,
            schema=RANGE_SCHEMA,
            supports_response=SupportsResponse.OPTIONAL,
        )
    hass.services.async_register(
        DOMAIN,
        SERVICE_EXPORT_DIAGNOSTICS,
        _export,
        supports_response=SupportsResponse.OPTIONAL,
    )
    return True


def _local(value: datetime) -> datetime:
    """A service datetime without a time zone is local time."""
    if value.tzinfo is None:
        return value.replace(tzinfo=dt_util.get_default_time_zone())
    return value


def _v1_persons(value: Any) -> list[str]:
    """The v1 person list, kept only as a list of valid ``person.*`` entity IDs (in
    order, once each); anything else is skipped and logged, so the one-way migration
    never fails on a malformed value."""
    if not isinstance(value, list):
        _LOGGER.warning("Configuration migration: the person list is not a list, skipped")
        return []
    valid = [
        p for p in value if isinstance(p, str) and p.startswith("person.") and valid_entity_id(p)
    ]
    if skipped := len(value) - len(valid):
        _LOGGER.warning("Configuration migration: %d invalid person entries skipped", skipped)
    return list(dict.fromkeys(valid))


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Config entry v1 -> v2 (spec §4.10).

    The person list (options over data, as 0.8.0 read it) becomes one ``person``
    subentry each (GPS auto, no personal sources); the data keeps the home zone, which
    becomes the unique ID. Retired options go: ``half_life_days`` (D6) and the 0.7.0
    ``holiday_calendar`` (the first day-type calendar unless a list is stored). Entry
    ID, device and entity unique IDs are unchanged; the store is not touched. A newer
    entry (a later release) is refused: Home Assistant then leaves it unloaded.
    """
    if entry.version > CONFIG_ENTRY_VERSION:
        return False
    if entry.version == 1:
        data, options = dict(entry.data), dict(entry.options)
        persons = _v1_persons(options.pop(CONF_PERSONS, None) or data.get(CONF_PERSONS) or [])
        zone = data.get(CONF_HOME_ZONE, DEFAULT_HOME_ZONE)
        options.pop(CONF_HALF_LIFE_DAYS, None)
        holiday = options.pop(CONF_HOLIDAY_CALENDAR, None)
        if holiday and CONF_DAY_TYPE_CALENDARS not in options:
            options[CONF_DAY_TYPE_CALENDARS] = [holiday]
        taken = {s.unique_id for s in entry.subentries.values()}
        for person_id in persons:
            if person_id in taken:
                continue
            sub = person_subentry(hass, person_id)
            hass.config_entries.async_add_subentry(
                entry,
                ConfigSubentry(
                    data=sub["data"],
                    subentry_type=sub["subentry_type"],
                    title=sub["title"],
                    unique_id=sub["unique_id"],
                ),
            )
        others = {e.unique_id for e in hass.config_entries.async_entries(DOMAIN) if e is not entry}
        hass.config_entries.async_update_entry(
            entry,
            data={CONF_HOME_ZONE: zone},
            options=options,
            unique_id=zone if zone not in others else entry.unique_id,
            version=2,
            minor_version=1,
        )
        _LOGGER.info("Configuration migrated to version 2: %d person subentries", len(persons))
        # the diagnostics' migration log: migrated by this start
        hass.data.setdefault(MIGRATED_ENTRIES, set()).add(entry.entry_id)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: HRPConfigEntry) -> bool:
    """Set up from a config entry."""
    coordinator = HRPCoordinator(hass, entry)
    await coordinator.async_config_entry_first_refresh()
    entry.runtime_data = coordinator
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    coordinator.async_start_rescore()  # the entities show the stored state meanwhile
    entry.async_on_unload(entry.add_update_listener(_async_entry_updated))
    return True


async def _async_entry_updated(hass: HomeAssistant, entry: HRPConfigEntry) -> None:
    """The entry changed: a person subentry was added, removed or changed (applied
    live, the other persons' models untouched), or the zone or the options changed
    (the entry reloads)."""
    if entry.state is not ConfigEntryState.LOADED:
        return
    coordinator = entry.runtime_data
    if coordinator.built_from != (dict(entry.data), dict(entry.options)):
        hass.config_entries.async_schedule_reload(entry.entry_id)
        return
    await coordinator.async_sync_persons(person_configs(entry))


async def async_unload_entry(hass: HomeAssistant, entry: HRPConfigEntry) -> bool:
    """Unload a config entry and persist learnt models."""
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded:
        await entry.runtime_data.async_unload()
        if entry.disabled_by is not None:  # disabled: nobody checks its inputs any more
            async_delete_entry_issues(hass, entry.entry_id)
    return unloaded


async def async_remove_entry(hass: HomeAssistant, entry: HRPConfigEntry) -> None:
    """The entry is deleted: its repair issues go with it."""
    async_delete_entry_issues(hass, entry.entry_id)


async def async_remove_config_entry_device(
    hass: HomeAssistant, entry: HRPConfigEntry, device: DeviceEntry
) -> bool:
    """Allow removing devices of persons no longer configured."""
    entry_id = entry.entry_id
    active = {f"{entry_id}_{HOUSE_DEVICE_SLUG}"} | {
        f"{entry_id}_{pid.split('.', 1)[1]}" for pid in entry.runtime_data.person_ids
    }
    return not any(dom == DOMAIN and ident in active for dom, ident in device.identifiers)

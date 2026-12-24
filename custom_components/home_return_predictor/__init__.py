"""Home Return Predictor: predicts who is coming home, when, and how sure it is."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import voluptuous as vol
from homeassistant.const import ATTR_ENTITY_ID, Platform
from homeassistant.core import HomeAssistant, ServiceCall, ServiceResponse, SupportsResponse
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.device_registry import DeviceEntry
from homeassistant.helpers.json import ExtendedJSONEncoder
from homeassistant.helpers.typing import ConfigType
from homeassistant.util import dt as dt_util

from .const import (
    ATTR_END,
    ATTR_PERSON,
    ATTR_START,
    DOMAIN,
    HOUSE_DEVICE_SLUG,
    SERVICE_EXCLUDE_ABSENCES,
    SERVICE_EXPORT_DIAGNOSTICS,
    SERVICE_INCLUDE_ABSENCES,
    SERVICE_RESET,
    SERVICE_RETRAIN,
)
from .coordinator import HRPConfigEntry, HRPCoordinator
from .diagnostics import async_get_config_entry_diagnostics
from .repairs import async_delete_entry_issues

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
    """Register services (once, independent of config entries)."""

    def _entry() -> HRPConfigEntry:
        entries: list[HRPConfigEntry] = hass.config_entries.async_loaded_entries(DOMAIN)
        if not entries:
            raise ServiceValidationError(translation_domain=DOMAIN, translation_key="not_loaded")
        return entries[0]

    def _persons(coordinator: HRPCoordinator, call: ServiceCall) -> list[str]:
        requested: list[str] = call.data.get(ATTR_PERSON) or list(coordinator.persons)
        for person_id in requested:
            if person_id not in coordinator.persons:
                raise ServiceValidationError(
                    translation_domain=DOMAIN,
                    translation_key="unknown_person",
                    translation_placeholders={ATTR_ENTITY_ID: person_id},
                )
        return requested

    async def _retrain(call: ServiceCall) -> None:
        coordinator = _entry().runtime_data
        await coordinator.async_retrain(_persons(coordinator, call))

    async def _reset(call: ServiceCall) -> None:
        coordinator = _entry().runtime_data
        for person_id in _persons(coordinator, call):
            await coordinator.async_reset(person_id)

    async def _range(call: ServiceCall, include: bool) -> ServiceResponse:
        coordinator = _entry().runtime_data
        persons = _persons(coordinator, call)
        start, end = (dt_util.as_utc(_local(call.data[k])) for k in (ATTR_START, ATTR_END))
        if not start < end:
            raise ServiceValidationError(translation_domain=DOMAIN, translation_key="bad_range")
        changed = await coordinator.async_exclude(persons, start, end, include=include)
        return {"changed": changed}

    async def _exclude(call: ServiceCall) -> ServiceResponse:
        return await _range(call, include=False)

    async def _include(call: ServiceCall) -> ServiceResponse:
        return await _range(call, include=True)

    async def _export(call: ServiceCall) -> ServiceResponse:
        entry = _entry()
        data = await async_get_config_entry_diagnostics(hass, entry)
        stamp = dt_util.now().strftime("%Y%m%d_%H%M%S")
        path = hass.config.path(f"{DOMAIN}_diagnostics_{stamp}.json")

        def _write() -> None:
            Path(path).write_text(
                json.dumps(data, cls=ExtendedJSONEncoder, indent=2), encoding="utf-8"
            )

        await hass.async_add_executor_job(_write)
        return {"path": path}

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


async def async_setup_entry(hass: HomeAssistant, entry: HRPConfigEntry) -> bool:
    """Set up from a config entry."""
    coordinator = HRPCoordinator(hass, entry)
    await coordinator.async_config_entry_first_refresh()
    entry.runtime_data = coordinator
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    coordinator.async_start_rescore()  # the entities show the stored state meanwhile
    return True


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

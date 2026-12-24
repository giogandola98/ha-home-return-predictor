"""Import the entries of the integration's old name, ``home_return_predictor`` (until 0.10).

1.0 renamed the integration domain to ``homeward``. Home Assistant only sets up a
custom integration that has a config entry, so the import is started by the user:
*Add integration → Homeward* offers it while entries of the old domain exist (and an
issue points there when Homeward already runs next to such entries).

For each old entry, in this order (nothing learnt is lost, nothing is renamed):

1. unload it, if loaded (the old integration may still be installed);
2. add a Homeward entry with the same title, data, options, versions, unique ID and
   person subentries (same subentry IDs), **disabled**, so that it is not set up yet;
3. copy the store to the new key, version unchanged; the old store (and its
   ``.v1.bak*`` backups) stay where they are, for a rollback;
4. move the devices and entities to the new entry: same entity IDs, same device IDs,
   the entry ID inside unique IDs and device identifiers replaced by the new one;
5. remove the old entry (its registry entries are no longer attached to it) and its
   repair issues;
6. enable the new entry, which sets it up; an entry of version 1 is migrated by
   :func:`async_migrate_entry` as usual.

An old entry whose home zone already has a Homeward entry is left alone.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from homeassistant.config_entries import (
    SOURCE_IGNORE,
    SOURCE_USER,
    ConfigEntry,
    ConfigEntryDisabler,
    ConfigEntryState,
    ConfigSubentryDataWithId,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.storage import Store
from homeassistant.helpers.typing import UNDEFINED
from homeassistant.loader import IntegrationNotFound, async_get_integration

from .const import CONF_HOME_ZONE, DEFAULT_HOME_ZONE, DOMAIN, STORAGE_KEY_PREFIX

_LOGGER = logging.getLogger(__name__)

LEGACY_DOMAIN = "home_return_predictor"
ISSUE_LEGACY_ENTRIES = "legacy_entries"
ISSUE_LEGACY_INSTALLED = "legacy_installed"


@dataclass(frozen=True)
class Imported:
    """One old entry imported: its old and new entry IDs and what was moved."""

    old_entry_id: str
    new_entry_id: str
    title: str
    devices: int
    entities: int
    store_copied: bool


def _zone(entry: ConfigEntry) -> str:
    """The home zone of an entry (version 1 entries had the domain as unique ID)."""
    if entry.unique_id and entry.unique_id.startswith("zone."):
        return entry.unique_id
    return entry.data.get(CONF_HOME_ZONE) or DEFAULT_HOME_ZONE


@callback
def legacy_entries(hass: HomeAssistant) -> list[ConfigEntry]:
    """Old entries still to import (not ignored, zone not configured in Homeward)."""
    taken = {_zone(e) for e in hass.config_entries.async_entries(DOMAIN, include_ignore=False)}
    return [
        e
        for e in hass.config_entries.async_entries(LEGACY_DOMAIN, include_ignore=False)
        if e.source != SOURCE_IGNORE and _zone(e) not in taken
    ]


async def async_legacy_installed(hass: HomeAssistant) -> bool:
    """Whether the old integration's files are still in ``custom_components``."""
    try:
        await async_get_integration(hass, LEGACY_DOMAIN)
    except IntegrationNotFound:
        return False
    return True


def _devices_have_one_entry() -> bool:
    """Home Assistant 2026.10 and later: a device belongs to one config entry, moved
    with ``new_config_entry_id`` (before: a set of entries, ``add_``/``remove_``)."""
    params = inspect.signature(dr.DeviceRegistry.async_update_device).parameters
    return "new_config_entry_id" in params


def _rekey(value: str, old_id: str, new_id: str) -> str:
    """Unique IDs and device identifiers start with the entry ID."""
    return new_id + value[len(old_id) :] if value.startswith(old_id) else value


class _StoreReader(Store[Any]):
    """Reads a store as it is: never migrates nor writes it (the old one stays intact)."""

    def __init__(self, hass: HomeAssistant, key: str) -> None:
        # Home Assistant 2026.10 refuses versions above max_readable_version (default:
        # the version); 2026.1 has no such check and no such argument
        extra = (
            {"max_readable_version": 1_000_000}
            if "max_readable_version" in inspect.signature(Store.__init__).parameters
            else {}
        )
        super().__init__(hass, 1, key, read_only=True, **extra)
        self.found: tuple[int, int] = (1, 1)

    async def _async_migrate_func(
        self, old_major_version: int, old_minor_version: int, old_data: Any
    ) -> Any:
        self.found = (old_major_version, old_minor_version)
        return old_data

    async def async_save(self, data: Any) -> None:
        """Read only."""


async def _async_copy_store(hass: HomeAssistant, old_id: str, new_id: str) -> bool:
    """Copy the old entry's store to the new key with its version unchanged (Homeward
    migrates it at setup as usual). Never overwrites a store of the new key."""
    reader = _StoreReader(hass, f"{LEGACY_DOMAIN}.{old_id}")
    data = await reader.async_load()
    if data is None:
        return False
    major, minor = reader.found
    target = Store[Any](hass, major, f"{STORAGE_KEY_PREFIX}.{new_id}", minor_version=minor)
    if await _StoreReader(hass, target.key).async_load() is not None:
        return False
    await target.async_save(data)
    return True


async def _async_import_one(hass: HomeAssistant, old: ConfigEntry) -> Imported:
    loaded = old.state is not ConfigEntryState.NOT_LOADED
    if loaded and (
        not old.state.recoverable or not await hass.config_entries.async_unload(old.entry_id)
    ):
        raise RuntimeError(f"cannot unload it (state {old.state}): restart and try again")
    new = ConfigEntry(
        data=dict(old.data),
        disabled_by=ConfigEntryDisabler.USER,
        discovery_keys=MappingProxyType({}),
        domain=DOMAIN,
        minor_version=old.minor_version,
        options=dict(old.options),
        pref_disable_new_entities=old.pref_disable_new_entities,
        pref_disable_polling=old.pref_disable_polling,
        source=SOURCE_USER,
        subentries_data=[
            ConfigSubentryDataWithId(
                data=dict(sub.data),
                subentry_id=sub.subentry_id,
                subentry_type=sub.subentry_type,
                title=sub.title,
                unique_id=sub.unique_id,
            )
            for sub in old.subentries.values()
        ],
        title=old.title,
        unique_id=old.unique_id,
        version=old.version,
    )
    await hass.config_entries.async_add(new)
    old_id, new_id = old.entry_id, new.entry_id
    try:
        copied = await _async_copy_store(hass, old_id, new_id)
    except Exception:
        await hass.config_entries.async_remove(new_id)  # nothing moved yet
        raise

    dev_reg = dr.async_get(hass)
    devices = dr.async_entries_for_config_entry(dev_reg, old_id)
    single_entry = _devices_have_one_entry()
    for device in devices:
        identifiers = {
            (DOMAIN, _rekey(ident, old_id, new_id)) if dom == LEGACY_DOMAIN else (dom, ident)
            for dom, ident in device.identifiers
        }
        if single_entry:
            dev_reg.async_update_device(device.id, new_identifiers=identifiers)
            continue
        subentries = device.config_entries_subentries.get(old_id) or {None}
        for number, sub in enumerate(sorted(subentries, key=lambda s: s or "")):
            dev_reg.async_update_device(
                device.id,
                add_config_entry_id=new_id,
                add_config_subentry_id=sub,
                new_identifiers=identifiers if number == 0 else UNDEFINED,
            )

    # the entities move before the devices drop the old entry: a device losing a config
    # entry takes that entry's entities with it
    ent_reg = er.async_get(hass)
    entities = er.async_entries_for_config_entry(ent_reg, old_id)
    for entity in entities:
        ent_reg.async_update_entity_platform(
            entity.entity_id,
            DOMAIN,
            new_config_entry_id=new_id,
            new_config_subentry_id=entity.config_subentry_id,
            new_unique_id=_rekey(entity.unique_id, old_id, new_id),
        )
    for device in devices:
        if single_entry:
            dev_reg.async_update_device(
                device.id,
                new_config_entry_id=new_id,
                new_config_subentry_id=device.config_subentry_id,
            )
        else:
            dev_reg.async_update_device(device.id, remove_config_entry_id=old_id)

    await hass.config_entries.async_remove(old_id)
    await hass.config_entries.async_set_disabled_by(new_id, None)
    _LOGGER.info(
        "Imported %s from %s: %d devices, %d entities, store %s",
        old.title,
        LEGACY_DOMAIN,
        len(devices),
        len(entities),
        "copied" if copied else "none",
    )
    return Imported(old_id, new_id, old.title, len(devices), len(entities), copied)


async def async_import_legacy(hass: HomeAssistant) -> list[Imported]:
    """Import every old entry still to import; one failing does not stop the others."""
    done: list[Imported] = []
    for old in legacy_entries(hass):
        try:
            done.append(await _async_import_one(hass, old))
        except Exception:
            _LOGGER.exception("Could not import %s from %s", old.title, LEGACY_DOMAIN)
    issues = ir.async_get(hass)
    for domain, issue_id in list(issues.issues):
        if domain == LEGACY_DOMAIN:
            ir.async_delete_issue(hass, LEGACY_DOMAIN, issue_id)
    await async_update_legacy_issues(hass)
    return done


async def async_update_legacy_issues(hass: HomeAssistant) -> None:
    """Point to the import while old entries are left, and to removing the old files."""
    if legacy_entries(hass):
        ir.async_create_issue(
            hass,
            DOMAIN,
            ISSUE_LEGACY_ENTRIES,
            is_fixable=False,
            is_persistent=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=ISSUE_LEGACY_ENTRIES,
        )
    else:
        ir.async_delete_issue(hass, DOMAIN, ISSUE_LEGACY_ENTRIES)
    if not legacy_entries(hass) and await async_legacy_installed(hass):
        ir.async_create_issue(
            hass,
            DOMAIN,
            ISSUE_LEGACY_INSTALLED,
            is_fixable=False,
            is_persistent=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=ISSUE_LEGACY_INSTALLED,
        )
    else:
        ir.async_delete_issue(hass, DOMAIN, ISSUE_LEGACY_INSTALLED)

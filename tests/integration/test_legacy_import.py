"""1.0: import the entries of the old name (``home_return_predictor``) into Homeward.

The registries are the frozen 0.8.0 ones (``fixtures/registry_0_8_0.json``) under the
old platform and identifier domain; the store is the v0.4 document (schema 1) of
``tests/model/fixtures/state_v1.json`` or an empty major-2 one.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from homeassistant.config_entries import SOURCE_USER, ConfigEntryState, ConfigFlow
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    MockModule,
    mock_config_flow,
    mock_integration,
    mock_platform,
)

from custom_components.homeward.const import (
    CONF_HOME_ZONE,
    CONF_PERSON,
    CONF_PERSONS,
    DOMAIN,
    STORAGE_VERSION,
    SUBENTRY_PERSON,
)
from custom_components.homeward.legacy import (
    ISSUE_LEGACY_ENTRIES,
    ISSUE_LEGACY_INSTALLED,
    LEGACY_DOMAIN,
    async_update_legacy_issues,
)

from .conftest import ALICE, BOB, HOME_LAT, HOME_LON, person_attrs
from .test_subentries import FIXTURE as REGISTRY_FIXTURE
from .test_subentries import _seed_registries

STORE_V1 = Path(__file__).resolve().parents[1] / "model" / "fixtures" / "state_v1.json"
EMPTY_STORE = {"schema": 3, "persons": {}}


class _OldFlow(ConfigFlow):
    """The old integration's config flow (version 1 entries need no migration)."""

    VERSION = 1


@pytest.fixture(autouse=True)
def old_flow() -> Generator[None]:
    with mock_config_flow(LEGACY_DOMAIN, _OldFlow):
        yield


def _mock_old_integration(hass: HomeAssistant, **module: Any) -> None:
    """The old integration still installed (a mock with a config flow platform)."""
    mock_integration(hass, MockModule(LEGACY_DOMAIN, **module))
    mock_platform(hass, f"{LEGACY_DOMAIN}.config_flow", None)


def _legacy_dump() -> dict[str, Any]:
    """The 0.8.0 registry fixture as the old integration wrote it (old domain)."""
    return json.loads(REGISTRY_FIXTURE.read_text().replace('"homeward"', f'"{LEGACY_DOMAIN}"'))


def _legacy_entry(
    hass: HomeAssistant, persons: list[str], zone: str = "zone.home", **kw: Any
) -> MockConfigEntry:
    """A version 1 entry of 0.5 – 0.8 (unique ID = the domain, persons in the data)."""
    entry = MockConfigEntry(
        domain=LEGACY_DOMAIN,
        title=kw.pop("title", "Home Return Predictor"),
        unique_id=LEGACY_DOMAIN,
        version=1,
        data={CONF_PERSONS: persons, CONF_HOME_ZONE: zone},
        options=kw.pop("options", {}),
        **kw,
    )
    entry.add_to_hass(hass)
    return entry


def _store(entry: MockConfigEntry, data: dict[str, Any], version: int = 2) -> dict[str, Any]:
    return {
        "version": version,
        "minor_version": 1,
        "key": f"{LEGACY_DOMAIN}.{entry.entry_id}",
        "data": data,
    }


async def _import(hass: HomeAssistant) -> dict[str, Any]:
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "legacy"
    assert result["menu_options"] == ["import_legacy", "new_home"]
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "import_legacy"}
    )
    await hass.async_block_till_done()
    return result


def _ids(hass: HomeAssistant, entry_id: str) -> tuple[dict[str, str], set[str]]:
    ent_reg, dev_reg = er.async_get(hass), dr.async_get(hass)
    entities = {e.entity_id: e.id for e in er.async_entries_for_config_entry(ent_reg, entry_id)}
    devices = {d.id for d in dr.async_entries_for_config_entry(dev_reg, entry_id)}
    return entities, devices


async def test_import_keeps_entities_devices_and_settings(
    hass: HomeAssistant, setup_home: None, hass_storage: dict[str, Any]
) -> None:
    """The v1 entry of the old name becomes a Homeward entry (then version 2 with its
    person subentries): same entity IDs and registry IDs, user changes kept, unique
    IDs and identifiers on the new entry, the old entry gone, its store left intact."""
    old = _legacy_entry(hass, [ALICE, BOB], options={"horizon_minutes": 120})
    _seed_registries(hass, old, _legacy_dump())
    hass_storage[f"{LEGACY_DOMAIN}.{old.entry_id}"] = _store(old, EMPTY_STORE)
    old_store = json.dumps(hass_storage[f"{LEGACY_DOMAIN}.{old.entry_id}"], sort_keys=True)
    entities_before, devices_before = _ids(hass, old.entry_id)
    renamed = {
        e.entity_id: e.name
        for e in er.async_entries_for_config_entry(er.async_get(hass), old.entry_id)
        if e.name
    }
    disabled = {
        e.entity_id
        for e in er.async_entries_for_config_entry(er.async_get(hass), old.entry_id)
        if e.disabled_by
    }
    assert entities_before and devices_before and renamed and disabled

    result = await _import(hass)

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "legacy_imported"
    assert result["description_placeholders"] == {"homes": "Home Return Predictor"}
    assert hass.config_entries.async_entries(LEGACY_DOMAIN) == []
    (new,) = hass.config_entries.async_entries(DOMAIN)
    assert new.state is ConfigEntryState.LOADED
    assert new.disabled_by is None
    assert new.version == 2 and new.unique_id == "zone.home"
    assert new.title == "Home Return Predictor"
    assert new.options["horizon_minutes"] == 120
    persons = {
        s.data[CONF_PERSON] for s in new.subentries.values() if s.subentry_type == SUBENTRY_PERSON
    }
    assert persons == {ALICE, BOB}

    entities_after, devices_after = _ids(hass, new.entry_id)
    # every old entity, with its registry ID (automations, device triggers); 1.0 also
    # has the per-person arrival sensors 0.8.0 did not have
    assert {k: v for k, v in entities_after.items() if k in entities_before} == entities_before
    assert set(entities_after) - set(entities_before) == {
        "sensor.alice_arrival",
        "sensor.bob_arrival",
    }
    assert devices_after == devices_before
    ent_reg, dev_reg = er.async_get(hass), dr.async_get(hass)
    for entity_id in entities_before:
        entry = ent_reg.async_get(entity_id)
        assert entry.platform == DOMAIN
        assert entry.unique_id.startswith(new.entry_id)
        assert old.entry_id not in entry.unique_id
    assert {k: ent_reg.async_get(k).name for k in renamed} == renamed
    assert {k for k in entities_before if ent_reg.async_get(k).disabled_by} == disabled
    for device_id in devices_after:
        device = dev_reg.async_get(device_id)
        owner = getattr(device, "config_entry_id", None)  # 2026.10: one entry per device
        assert (owner == new.entry_id) if owner else device.config_entries == {new.entry_id}
        assert {d for d, _ in device.identifiers} == {DOMAIN}
        assert all(i.startswith(new.entry_id) for _, i in device.identifiers)
    assert hass.states.get("sensor.alice_return_probability") is not None
    # the old store stays for a rollback, untouched; Homeward has its own copy
    assert json.dumps(hass_storage[f"{LEGACY_DOMAIN}.{old.entry_id}"], sort_keys=True) == old_store
    assert f"{DOMAIN}.{new.entry_id}" in hass_storage
    assert not ir.async_get(hass).async_get_issue(DOMAIN, ISSUE_LEGACY_ENTRIES)


async def test_import_copies_a_v04_store_that_homeward_then_migrates(
    hass: HomeAssistant, setup_home: None, hass_storage: dict[str, Any]
) -> None:
    """A store still at version 1 (v0.4) is copied as it is; Homeward's own store
    migration then runs on the copy, and the old one is not rewritten."""
    await hass.config.async_set_time_zone("Europe/Rome")
    a = "person.a"
    hass.states.async_set(a, "home", person_attrs("A"))
    old = _legacy_entry(hass, [a])
    document = json.loads(STORE_V1.read_text())
    document["key"] = f"{LEGACY_DOMAIN}.{old.entry_id}"
    hass_storage[document["key"]] = document
    before = json.dumps(document, sort_keys=True)

    result = await _import(hass)

    assert result["reason"] == "legacy_imported"
    (new,) = hass.config_entries.async_entries(DOMAIN)
    assert new.state is ConfigEntryState.LOADED
    await hass.async_block_till_done()
    stored = hass_storage[f"{DOMAIN}.{new.entry_id}"]
    assert stored["version"] == STORAGE_VERSION
    assert stored["data"]["schema"] == 3
    assert a in stored["data"]["persons"]
    assert json.dumps(hass_storage[document["key"]], sort_keys=True) == before
    assert new.runtime_data.storage.migration["from_version"] == 1


async def test_without_old_entries_the_flow_is_the_usual_one(hass: HomeAssistant) -> None:
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"


async def test_new_home_instead_of_importing(hass: HomeAssistant, setup_home: None) -> None:
    """Declining the import goes to the usual form; the old entry is not touched."""
    old = _legacy_entry(hass, [ALICE])
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"next_step_id": "new_home"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert hass.config_entries.async_get_entry(old.entry_id) is old


async def test_a_zone_already_in_homeward_is_not_imported(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """An old entry for a zone Homeward already has is left alone (no menu)."""
    _legacy_entry(hass, [ALICE])
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"


async def test_loaded_old_entry_is_unloaded_first(
    hass: HomeAssistant, setup_home: None, hass_storage: dict[str, Any]
) -> None:
    """With the old integration still installed and running, its entry is unloaded
    before anything moves; afterwards an issue says to remove the old files."""
    unload = AsyncMock(return_value=True)
    _mock_old_integration(
        hass, async_setup_entry=AsyncMock(return_value=True), async_unload_entry=unload
    )
    old = _legacy_entry(hass, [ALICE, BOB])
    assert await hass.config_entries.async_setup(old.entry_id)
    assert old.state is ConfigEntryState.LOADED
    _seed_registries(hass, old, _legacy_dump())
    hass_storage[f"{LEGACY_DOMAIN}.{old.entry_id}"] = _store(old, EMPTY_STORE)

    result = await _import(hass)

    assert result["reason"] == "legacy_imported"
    unload.assert_awaited_once()
    (new,) = hass.config_entries.async_entries(DOMAIN)
    assert new.state is ConfigEntryState.LOADED
    assert ir.async_get(hass).async_get_issue(DOMAIN, ISSUE_LEGACY_INSTALLED)


async def test_failed_import_leaves_the_old_entry(
    hass: HomeAssistant, setup_home: None, hass_storage: dict[str, Any]
) -> None:
    """An old entry that cannot be unloaded is not imported and stays as it was."""
    _mock_old_integration(
        hass,
        async_setup_entry=AsyncMock(return_value=True),
        async_unload_entry=AsyncMock(return_value=False),
    )
    old = _legacy_entry(hass, [ALICE])
    assert await hass.config_entries.async_setup(old.entry_id)

    result = await _import(hass)

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "legacy_import_failed"
    assert hass.config_entries.async_entries(DOMAIN) == []
    assert hass.config_entries.async_get_entry(old.entry_id) is old


async def test_issue_while_old_entries_are_left(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Homeward running beside an old entry of another zone: an issue points to the
    import; it goes once nothing is left to import."""
    hass.states.async_set(
        "zone.work", "0", {"latitude": HOME_LAT + 0.1, "longitude": HOME_LON, "radius": 100}
    )
    other = _legacy_entry(hass, [ALICE], zone="zone.work", title="Work")
    await async_update_legacy_issues(hass)
    assert ir.async_get(hass).async_get_issue(DOMAIN, ISSUE_LEGACY_ENTRIES)
    await hass.config_entries.async_remove(other.entry_id)
    await async_update_legacy_issues(hass)
    assert not ir.async_get(hass).async_get_issue(DOMAIN, ISSUE_LEGACY_ENTRIES)


@pytest.mark.parametrize("installed", [True, False])
async def test_issues_checked_at_start(hass: HomeAssistant, installed: bool) -> None:
    """``async_setup`` checks the issues once Home Assistant has started."""
    if installed:
        _mock_old_integration(hass)
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()
    assert bool(ir.async_get(hass).async_get_issue(DOMAIN, ISSUE_LEGACY_INSTALLED)) is installed

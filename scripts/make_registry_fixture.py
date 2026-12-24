"""Regenerate ``tests/integration/fixtures/registry_0_8_0.json``.

The fixture is the device and entity registry that 0.8.0 itself writes for a version 1
config entry with two synthetic persons (one entity renamed and one disabled by the
user), dumped by ``tests/integration/registry_dump.py``. The config entry migration
test (``test_subentries``) seeds the registries from it and checks that the
registries are unchanged after the migration to subentries. It runs as a test, from a
checkout of 0.8.0; the fixture itself is frozen::

    git worktree add /tmp/hrp-0.8.0 v0.8.0
    cp tests/integration/registry_dump.py /tmp/hrp-0.8.0/tests/integration/
    cp scripts/make_registry_fixture.py /tmp/hrp-0.8.0/tests/integration/test_make_fixture.py
    (cd /tmp/hrp-0.8.0 && python -m pytest tests/integration/test_make_fixture.py)
    cp /tmp/hrp-0.8.0/tests/integration/fixtures/registry_0_8_0.json tests/integration/fixtures/
"""

from __future__ import annotations

import json
from pathlib import Path

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.const import CONF_HOME_ZONE, CONF_PERSONS, DOMAIN

from .conftest import ALICE, BOB  # type: ignore[import-not-found]
from .registry_dump import dump_registries  # type: ignore[import-not-found]

OUT = Path(__file__).parent / "fixtures" / "registry_0_8_0.json"


async def test_make(hass: HomeAssistant, setup_home: None) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Homeward",
        unique_id=DOMAIN,
        data={CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: "zone.home"},
        options={},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    ent_reg = er.async_get(hass)
    ent_reg.async_update_entity("sensor.alice_return_probability", name="Alice back")
    ent_reg.async_update_entity(
        "binary_sensor.bob_on_trip", disabled_by=er.RegistryEntryDisabler.USER
    )
    await hass.async_block_till_done()
    OUT.parent.mkdir(exist_ok=True)
    dump = dump_registries(hass, entry.entry_id)
    OUT.write_text(json.dumps(dump, indent=1, sort_keys=True) + "\n")

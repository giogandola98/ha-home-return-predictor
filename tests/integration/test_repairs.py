"""Input diagnostics as repair issues (spec §4.9, §4.11): one issue per input problem."""

from __future__ import annotations

import math

from homeassistant.core import HomeAssistant
from homeassistant.helpers import issue_registry as ir
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.const import CONF_HOME_ZONE, CONF_PERSONS, DOMAIN

from .conftest import ALICE, BOB, HOME_LAT, HOME_LON, person_attrs


def _issues(hass: HomeAssistant) -> list[ir.IssueEntry]:
    return [i for (domain, _id), i in ir.async_get(hass).issues.items() if domain == DOMAIN]


async def _setup(hass: HomeAssistant, zone: str = "zone.home") -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Home Return Predictor",
        unique_id=DOMAIN,
        data={CONF_PERSONS: [ALICE, BOB], CONF_HOME_ZONE: zone},
        options={},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def test_person_without_history_and_tracker(hass: HomeAssistant, setup_home: None) -> None:
    """Review focus 3: entities exist, the probability is finite (the base rate),
    maturity 0, no exception, exactly one repair issue; the reason says ``gps: none``."""
    hass.states.async_set(BOB, "not_home", {"friendly_name": "Bob"})  # no tracker at all
    entry = await _setup(hass)
    coordinator = entry.runtime_data
    await coordinator.async_refresh()
    await hass.async_block_till_done()
    probability = hass.states.get("sensor.bob_return_probability")
    assert probability is not None and math.isfinite(float(probability.state))
    assert float(hass.states.get("sensor.bob_model_maturity").state) == 0
    for entity_id in ("sensor.bob_return_eta", "binary_sensor.bob_returning", "select.bob_mode"):
        assert hass.states.get(entity_id) is not None, entity_id
    reason = hass.states.get("sensor.bob_return_reason")
    assert "gps: none" in reason.state
    assert reason.attributes["parts"]["gps"] == "none"
    issues = _issues(hass)
    assert len(issues) == 1
    issue = issues[0]
    assert issue.translation_key == "no_gps_tracker"
    assert issue.translation_placeholders == {"person": "Bob", "entity_id": BOB}
    assert issue.severity == ir.IssueSeverity.WARNING and not issue.is_fixable
    # Updates do not add a second issue for the same problem.
    await coordinator.async_refresh()
    assert len(_issues(hass)) == 1

    # The tracker reports coordinates: the issue goes away.
    hass.states.async_set(BOB, "not_home", person_attrs("Bob", HOME_LAT + 0.05, HOME_LON))
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert _issues(hass) == []
    assert hass.states.get("sensor.bob_return_reason").attributes["parts"]["gps"] != "none"


async def test_router_tracker_without_coordinates(hass: HomeAssistant, setup_home: None) -> None:
    tracker = "device_tracker.bob_router"
    hass.states.async_set(tracker, "unavailable")
    attrs = {"friendly_name": "Bob", "device_trackers": [tracker], "source": tracker}
    hass.states.async_set(BOB, "home", attrs)
    entry = await _setup(hass)
    coordinator = entry.runtime_data
    assert _issues(hass) == []  # tracker not reporting yet: undecided, no issue
    hass.states.async_set(tracker, "home", {"source_type": "router"})
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    issues = _issues(hass)
    assert [i.translation_key for i in issues] == ["no_gps_tracker"]
    # unavailable again: undecided, the issue stays as it is
    hass.states.async_set(tracker, "unavailable")
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert len(_issues(hass)) == 1


async def test_home_zone_without_coordinates(hass: HomeAssistant, setup_home: None) -> None:
    entry = await _setup(hass, zone="zone.cabin")
    coordinator = entry.runtime_data
    issues = _issues(hass)
    assert [i.translation_key for i in issues] == ["home_zone_missing"]
    assert issues[0].translation_placeholders == {"zone": "zone.cabin"}
    hass.states.async_set(
        "zone.cabin", "0", {"latitude": HOME_LAT, "longitude": HOME_LON, "radius": 50}
    )
    await hass.async_block_till_done()
    await coordinator.async_refresh()
    assert _issues(hass) == []


async def test_issues_are_removed_with_the_entry(hass: HomeAssistant, setup_home: None) -> None:
    hass.states.async_set(BOB, "not_home", {"friendly_name": "Bob"})
    entry = await _setup(hass, zone="zone.cabin")
    assert len(_issues(hass)) == 2  # one per problem: Bob's tracker, the zone
    assert await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert _issues(hass) == []


async def test_no_issue_for_persons_with_gps(hass: HomeAssistant, setup_home: None) -> None:
    await _setup(hass)
    assert _issues(hass) == []


async def test_a_person_no_longer_configured_loses_its_issue(
    hass: HomeAssistant, setup_home: None
) -> None:
    hass.states.async_set(BOB, "not_home", {"friendly_name": "Bob"})
    entry = await _setup(hass)
    assert len(_issues(hass)) == 1
    hass.config_entries.async_update_entry(entry, options={CONF_PERSONS: [ALICE]})
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert _issues(hass) == []

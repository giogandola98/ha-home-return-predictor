"""Diagnostics tests."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.home_return_predictor.diagnostics import (
    async_get_config_entry_diagnostics,
)

from .conftest import ALICE, BOB


async def test_diagnostics(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Diagnostics contain per-person data."""
    coordinator = loaded_entry.runtime_data
    coordinator.last_predictions[ALICE].reason["latitude"] = 45.0
    data = await async_get_config_entry_diagnostics(hass, loaded_entry)
    assert set(data["persons"]) == {ALICE, BOB}
    alice = data["persons"][ALICE]
    assert alice["mode"] == "auto"
    assert alice["episodes"] == {"e": 0, "t": 0, "x": 0}
    assert alice["maturity"]["maturity"] >= 0
    assert alice["maturity"]["scored_absences"] == 0
    assert alice["last_prediction"]["is_home"] is True
    assert alice["score_records"] == [] and alice["open_landmarks"] == 0
    assert "prediction_log" not in alice  # the v0.4 log is gone (0.5.0)
    assert set(alice["gps_calibration"]) == {"cells", "pending"}
    assert alice["gps_calibration"]["cells"]["approach_near"] == {"b": 2.079, "lr": 8.0, "n": 0}
    assert data["house"]["occupied"] is True
    # coordinate keys are dropped, not only redacted (spec §4.11)
    assert "latitude" not in alice["last_prediction"]["reason"]
    assert alice["active_model"] == "ensemble"
    assert data["storage_schema"] == 3
    assert "challenger" not in data
    # Task 16b: the timing calibration state (identity without scored absences)
    timing = alice["timing_calibration"]
    assert timing["enabled"] is False  # shipped off (calibration.ENABLED)
    assert timing["absences"] == 0 and timing["weight"] == 0.0
    assert timing["knots"] == timing["levels"] == [0.25, 0.5, 0.75]
    assert timing["max_deviation"] == 0.0


def _keys(node: Any) -> set[str]:
    if isinstance(node, dict):
        out = {str(k) for k in node}
        for value in node.values():
            out |= _keys(value)
        return out
    if isinstance(node, list | tuple):
        return set().union(*(_keys(v) for v in node)) if node else set()
    return set()


async def test_diagnostics_task18(hass: HomeAssistant, loaded_entry: MockConfigEntry) -> None:
    """Spec §4.11 / Task 18: reliability table, ensemble weights, cell intercepts, the
    Phase 5 state (day types, on trip, announced return, exclusions, calibration,
    person subentries); no coordinate key and no person's friendly name."""
    coordinator = loaded_entry.runtime_data
    coordinator.last_predictions[ALICE].reason["longitude"] = 9.0
    await coordinator.async_set_announced_return(dt_util.utcnow() + timedelta(hours=3))
    data = await async_get_config_entry_diagnostics(hass, loaded_entry)
    alice = data["persons"][ALICE]

    # the reliability table of the score window (7 bins, served and habit)
    assert set(alice["reliability"]) == {"served", "habit"}
    assert len(alice["reliability"]["served"]) == 7
    assert set(alice["reliability"]["served"][0]) == {
        "lower",
        "upper",
        "n",
        "predicted",
        "observed",
    }
    assert len(alice["ensemble_weights"]) == 9
    assert alice["gps_calibration"]["cells"]["approach_near"]["b"] == 2.079

    # Phase 5
    assert alice["day_types"] == {"stored": {"w": 0, "r": 0}, "departure": None}
    assert alice["rest_day_now"] in (True, False)
    assert alice["on_trip"] is None  # at home: no absence, no trip
    assert alice["exclusions"] == {
        "excluded_absences": 0,
        "set_aside_records": 0,
        "co_arrival_shift": [0, 0],
    }
    assert alice["timing_calibration"]["enabled"] is False
    assert alice["subentry"]["data"]["person"] == ALICE
    assert alice["subentry"]["title"] == "**REDACTED**"
    assert alice["subentry"]["config"]["gps"] is True
    announced = data["announced_return"]
    assert announced["value"] is not None and announced["set_at"] is not None
    assert announced["in_force"] is False  # someone is home
    assert set(data["day_type_sources"]) == {"house", "persons"}

    # privacy: no coordinate key anywhere, no friendly name anywhere
    keys = _keys(data)
    assert not keys & {"latitude", "longitude"}
    dump = json.dumps(data, default=str)
    for name in ("Alice", "Bob"):
        assert name not in dump
    # the trackers are counted, not listed
    assert alice["trackers"] == 1

"""Diagnostics tests."""

from __future__ import annotations

from homeassistant.core import HomeAssistant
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
    assert alice["last_prediction"]["reason"]["latitude"] == "**REDACTED**"
    assert alice["active_model"] == "ensemble"
    assert data["storage_schema"] == 3
    assert "challenger" not in data
    # Task 16b: the timing calibration state (identity without scored absences)
    timing = alice["timing_calibration"]
    assert timing["enabled"] is False  # shipped off (calibration.ENABLED)
    assert timing["absences"] == 0 and timing["weight"] == 0.0
    assert timing["knots"] == timing["levels"] == [0.25, 0.5, 0.75]
    assert timing["max_deviation"] == 0.0

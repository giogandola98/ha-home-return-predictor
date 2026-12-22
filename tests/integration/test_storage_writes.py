"""Store writes (spec §4.3, A14): only on transitions, closes, option changes and a timer."""

from __future__ import annotations

from datetime import timedelta
from typing import Any
from unittest.mock import patch

from freezegun.api import FrozenDateTimeFactory
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.home_return_predictor.storage import HRPStore

from .conftest import ALICE, HOME_LAT, HOME_LON, person_attrs

BUFFER_FLUSH_MINUTES = 30  # coordinator.BUFFER_FLUSH_MINUTES (literal: also runs on 0.4)

MAX_WRITES_PER_DAY_AWAY = 60  # spec A14 (v0.4: up to 144 a day)


def _lat(meters_north: float) -> float:
    return HOME_LAT + meters_north / 111_195


async def _step(hass: HomeAssistant, freezer: FrozenDateTimeFactory, minutes: float) -> None:
    """Advance the clock by one update interval and run the coordinator's update.

    The update is awaited explicitly: on older Home Assistant cores (2026.2, as
    resolved by CI on Python 3.13) ``async_block_till_done`` does not wait for the
    executor jobs of a timer-started refresh, so the frozen clock ran ahead of the
    updates and the periodic refreshes thinned out (no arrival was ever confirmed).
    Timers (the buffer flush, the delayed store save) still fire from the clock.
    """
    freezer.tick(timedelta(minutes=minutes))
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    for entry in hass.config_entries.async_entries("home_return_predictor"):
        if entry.state is ConfigEntryState.LOADED:
            await entry.runtime_data.async_refresh()
    await hass.async_block_till_done()


async def test_a_day_away_writes_at_most_60_times(
    hass: HomeAssistant,
    setup_home: None,
    config_entry: MockConfigEntry,
    hass_storage: dict[str, Any],
    freezer: FrozenDateTimeFactory,
) -> None:
    writes: list[Any] = []
    original = Store._async_write_data

    async def _count(self: Store, data: dict) -> None:
        writes.append(dt_util.utcnow())
        await original(self, data)

    freezer.move_to("2026-03-02 06:00:00+00:00")
    with patch.object(HRPStore, "_async_write_data", _count):
        assert await hass.config_entries.async_setup(config_entry.entry_id)
        await hass.async_block_till_done()
        await _step(hass, freezer, 30)
        writes.clear()  # the setup writes are not part of the day

        # 06:30 Alice leaves; GPS fixes every 10 minutes; updates every 2 minutes.
        hass.states.async_set(ALICE, "not_home", person_attrs("Alice", _lat(3_000), HOME_LON))
        await hass.async_block_till_done()
        for i in range(10 * 60 // 2):  # ten hours away
            if i % 5 == 0:
                distance = 3_000 + 2_000 * ((i // 5) % 7)
                hass.states.async_set(
                    ALICE, "not_home", person_attrs("Alice", _lat(distance), HOME_LON)
                )
            await _step(hass, freezer, 2)
        # 16:30 back home, then the rest of the day at home.
        hass.states.async_set(ALICE, "home", person_attrs("Alice"))
        await hass.async_block_till_done()
        for _ in range(7 * 60 // 2):
            await _step(hass, freezer, 2)

        assert len(writes) <= MAX_WRITES_PER_DAY_AWAY, len(writes)
        # Stronger: while away, one write per buffer flush plus the transitions.
        assert len(writes) <= 10 * 60 // BUFFER_FLUSH_MINUTES + 4, len(writes)
        runtime = config_entry.runtime_data.persons[ALICE]
        assert runtime.model.episode_counts()["e"] == 1  # the absence closed once
        assert len(writes) >= 3  # leave, buffer flushes, return: still persisted
        # the open-absence buffer was persisted during the day (timer), not only at the end
        assert any(
            dt_util.parse_datetime("2026-03-02 08:00:00+00:00")
            < w
            < dt_util.parse_datetime("2026-03-02 16:30:00+00:00")
            for w in writes
        )
    assert await hass.config_entries.async_unload(config_entry.entry_id)
    await hass.async_block_till_done()

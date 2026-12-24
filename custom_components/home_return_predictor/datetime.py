"""Datetime platform: the announced return of the house (spec §4.5, D5)."""

from __future__ import annotations

from datetime import datetime

from homeassistant.components.datetime import ENTITY_ID_FORMAT, DateTimeEntity
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.restore_state import RestoreEntity
from homeassistant.util import dt as dt_util

from .const import KEY_HOUSE_EXPECTED_RETURN
from .coordinator import HRPConfigEntry, HRPCoordinator
from .entity import HRPHouseEntity

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    entry: HRPConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the datetime entity."""
    async_add_entities([HouseExpectedReturnDateTime(entry.runtime_data)])


class HouseExpectedReturnDateTime(HRPHouseEntity, DateTimeEntity, RestoreEntity):
    """When the house will be occupied again, as announced by the user.

    While the house is empty and the time lies ahead, the house distribution is a
    step at it (``source: announced``): every house sensor follows it. It clears
    itself when someone arrives. The value survives a restart (restored state).
    """

    def __init__(self, coordinator: HRPCoordinator) -> None:
        """Initialize the entity."""
        super().__init__(coordinator, KEY_HOUSE_EXPECTED_RETURN, ENTITY_ID_FORMAT)

    @property
    def available(self) -> bool:
        """Always settable, even before the first aggregate."""
        return True

    @property
    def native_value(self) -> datetime | None:
        """The announced return (UTC), None when not set."""
        return self.coordinator.announced_return

    async def async_added_to_hass(self) -> None:
        """Restore the announced return across a restart."""
        await super().async_added_to_hass()
        if self.coordinator.announced_return is not None:
            return
        last = await self.async_get_last_state()
        if last is None or (value := dt_util.parse_datetime(last.state)) is None:
            return
        await self.coordinator.async_set_announced_return(value)

    async def async_set_value(self, value: datetime) -> None:
        """Announce a return (the house sensors follow at once)."""
        await self.coordinator.async_set_announced_return(value)
        self.async_write_ha_state()

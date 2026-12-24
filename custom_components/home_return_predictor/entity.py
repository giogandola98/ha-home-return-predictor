"""Base entities and device info."""

from __future__ import annotations

from datetime import datetime

from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN, HOUSE_DEVICE_SLUG, NAME
from .coordinator import HouseResult, HRPCoordinator, PersonResult, PersonRuntime
from .hrp_core.house import ANNOUNCED


class HRPEntity(CoordinatorEntity[HRPCoordinator]):
    """Common base: translated names, fixed entity_id independent of language."""

    _attr_has_entity_name = True

    def __init__(self, coordinator: HRPCoordinator, key: str, entity_id_format: str) -> None:
        """Initialize the entity."""
        super().__init__(coordinator)
        self._attr_translation_key = key
        self._key = key
        self._entity_id_format = entity_id_format


class HRPPersonEntity(HRPEntity):
    """Entity attached to a person device."""

    def __init__(
        self,
        coordinator: HRPCoordinator,
        person_id: str,
        key: str,
        entity_id_format: str,
    ) -> None:
        """Initialize the entity."""
        super().__init__(coordinator, key, entity_id_format)
        self.person_id = person_id
        slug = person_id.split(".", 1)[1]
        entry_id = coordinator.config_entry.entry_id
        self._attr_unique_id = f"{entry_id}_{slug}_{key}"
        # Explicit entity_id so it never depends on the UI language.
        self.entity_id = entity_id_format.format(f"{slug}_{key}")
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, f"{entry_id}_{slug}")},
            name=coordinator.person_name(person_id),
            manufacturer=NAME,
            entry_type=DeviceEntryType.SERVICE,
        )

    async def async_added_to_hass(self) -> None:
        """Register with the coordinator (removed with the person, spec §4.10)."""
        await super().async_added_to_hass()
        self.coordinator.async_track_person_entity(self.person_id, self, True)

    async def async_will_remove_from_hass(self) -> None:
        """Unregister from the coordinator."""
        self.coordinator.async_track_person_entity(self.person_id, self, False)
        await super().async_will_remove_from_hass()

    @property
    def runtime(self) -> PersonRuntime:
        """Runtime state of the person."""
        return self.coordinator.persons[self.person_id]

    @property
    def result(self) -> PersonResult | None:
        """Latest result for the person."""
        data = self.coordinator.data
        return data.persons.get(self.person_id) if data else None

    @property
    def available(self) -> bool:
        """Available when a result exists."""
        return super().available and self.result is not None


class HRPHouseEntity(HRPEntity):
    """Entity attached to the house device."""

    def __init__(self, coordinator: HRPCoordinator, key: str, entity_id_format: str) -> None:
        """Initialize the entity."""
        super().__init__(coordinator, key, entity_id_format)
        entry_id = coordinator.config_entry.entry_id
        self._attr_unique_id = f"{entry_id}_{key}"
        self.entity_id = entity_id_format.format(key)
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, f"{entry_id}_{HOUSE_DEVICE_SLUG}")},
            translation_key=HOUSE_DEVICE_SLUG,
            manufacturer=NAME,
            entry_type=DeviceEntryType.SERVICE,
        )

    @property
    def house(self) -> HouseResult | None:
        """Latest aggregate."""
        data = self.coordinator.data
        return data.house if data else None

    @property
    def available(self) -> bool:
        """Available when a result exists."""
        return super().available and self.house is not None

    def house_attributes(self) -> dict[str, object]:
        """Attributes shared by all house entities (used by blueprints)."""
        house = self.house
        if house is None:
            return {}
        attributes = {
            "occupied": house.occupied,
            "persons_home": house.persons_home,
            "returning_persons": house.returning_persons,
            "mode": house.mode,
            "advisory": house.advisory,
            "away_probability": round(house.away_probability * 100, 1),
            "persons_unknown": house.persons_unknown,
            # spec §4.8: the co-arrival share (2+ persons) and who is in the same car now
            "co_arrival": round(house.rho, 3),
            "together": house.together,
            # Per-person returns (probability in %, like the sensors): the blueprint
            # judges each one on its own instead of pairing the combined house
            # probability with the earliest ETA.
            "candidates": [self._candidate(*c) for c in house.candidates],
        }
        if house.announced is not None:  # the announced return drives the house now
            attributes["source"] = ANNOUNCED
            attributes["announced"] = house.announced.isoformat()
        if len(self.coordinator.person_ids) < 2:  # no co-arrival to learn alone
            del attributes["co_arrival"]
        return attributes

    def _candidate(
        self, pid: str | None, probability: float, eta: datetime | None
    ) -> dict[str, object]:
        """One return of the ``candidates`` attribute (probability in %)."""
        out: dict[str, object] = {
            "person": pid,
            "probability": round(probability * 100, 1),
            "eta": eta.isoformat() if eta else None,
            "advisory": (False if pid is None else self.coordinator.data.persons[pid].advisory),
        }
        if pid is None:  # the announced return (``datetime.house_expected_return``)
            out["source"] = ANNOUNCED
        return out

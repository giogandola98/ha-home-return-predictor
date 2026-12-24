"""Sensor platform."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from homeassistant.components.sensor import (
    ENTITY_ID_FORMAT,
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.const import PERCENTAGE, EntityCategory, UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import (
    KEY_ARRIVAL,
    KEY_HOUSE_EXPECTED_ABSENCE,
    KEY_HOUSE_NEXT_ARRIVAL,
    KEY_HOUSE_NEXT_RETURN_ETA,
    KEY_HOUSE_RETURN_PROBABILITY,
    KEY_MODEL_MATURITY,
    KEY_RETURN_ETA,
    KEY_RETURN_PROBABILITY,
    KEY_RETURN_REASON,
    LONG_ABSENCE_HOURS,
    SHORT_ABSENCE_HOURS,
)
from .coordinator import HouseResult, HRPConfigEntry, HRPCoordinator
from .entity import HRPHouseEntity, HRPPersonEntity
from .hrp_core.survival import CDF_POINTS, QUANTILES

PARALLEL_UPDATES = 0


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


async def async_setup_entry(
    hass: HomeAssistant,
    entry: HRPConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up sensors."""
    coordinator = entry.runtime_data

    def persons(person_ids: list[str]) -> list[SensorEntity]:
        entities: list[SensorEntity] = []
        for person_id in person_ids:
            entities += [
                ReturnProbabilitySensor(coordinator, person_id),
                ReturnEtaSensor(coordinator, person_id),
                ModelMaturitySensor(coordinator, person_id),
                ReturnReasonSensor(coordinator, person_id),
                PersonArrivalSensor(coordinator, person_id),
            ]
        return entities

    coordinator.async_add_entity_adder(lambda ids: async_add_entities(persons(ids)))
    entities = persons(coordinator.person_ids)
    entities += [
        HouseReturnProbabilitySensor(coordinator),
        HouseNextReturnEtaSensor(coordinator),
        HouseNextArrivalSensor(coordinator),
        HouseExpectedAbsenceSensor(coordinator),
    ]
    async_add_entities(entities)


class HRPPersonSensor(HRPPersonEntity, SensorEntity):
    """Base person sensor."""

    _key_name: str

    def __init__(self, coordinator: HRPCoordinator, person_id: str) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, person_id, self._key_name, ENTITY_ID_FORMAT)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """All person sensors expose the effective mode."""
        result = self.result
        if result is None:
            return {}
        return {
            "mode": result.effective_mode,
            "advisory": result.advisory,
            "state_unknown": result.state_unknown,
        }


class ReturnProbabilitySensor(HRPPersonSensor):
    """Probability of returning within the horizon."""

    _key_name = KEY_RETURN_PROBABILITY
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 0

    @property
    def native_value(self) -> float | None:
        """Return the probability in percent."""
        result = self.result
        if result is None or result.prediction is None:
            return None
        return round(result.prediction.probability * 100, 1)


class ReturnEtaSensor(HRPPersonSensor):
    """Estimated arrival time."""

    _key_name = KEY_RETURN_ETA
    _attr_device_class = SensorDeviceClass.TIMESTAMP

    @property
    def native_value(self) -> datetime | None:
        """Return the fused ETA whenever the person is away (unknown at home)."""
        result = self.result
        if result is None or result.is_home is not False or result.prediction is None:
            return None
        return result.prediction.eta

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the ETA components."""
        attrs = super().extra_state_attributes
        if (result := self.result) is not None and (pred := result.prediction) is not None:
            attrs["eta_habit"] = _iso(pred.eta_habit)
            attrs["eta_position"] = _iso(pred.eta_position)
            attrs["probability"] = round(pred.probability, 3)
        return attrs


def _round(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None


class ModelMaturitySensor(HRPPersonSensor):
    """How well the model knows the person."""

    _key_name = KEY_MODEL_MATURITY
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 0
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> float | None:
        """Return maturity in percent."""
        result = self.result
        return round(result.maturity.maturity * 100, 1) if result else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return maturity details."""
        attrs = super().extra_state_attributes
        if (result := self.result) is not None:
            report = result.maturity
            per_return = round(report.false_alarms / report.hits, 3) if report.hits else None
            attrs.update(
                # spec §4.11 (0.5.0): the inputs of the episode-based maturity
                coverage=_round(report.coverage, 3),
                hits=report.hits,
                false_alarms=report.false_alarms,
                scored_absences=report.scored_absences,
                observed_days=report.observed_days,
                median_lead_minutes=_round(report.median_lead_minutes, 1),
                brier_skill=_round(report.brier_skill, 4),
                # 0.6.0: what was served (habits + GPS) and how the published q25 holds
                served_brier_skill=_round(report.served_brier_skill, 4),
                arrival_q25_coverage=_round(report.arrival_q25_coverage, 3),
                # v0.4 names kept, mapped onto the same window
                episodes=report.episodes,
                effective_episodes=report.scored_absences,
                resolved_predictions=report.scored_landmarks,
                brier_score=_round(report.habit_brier, 4),
                baseline_brier_score=_round(report.baseline_brier, 4),
                brier_skill_score=_round(report.brier_skill, 4),
                return_recall=_round(report.coverage, 3),
                false_alarms_per_return=per_return,
                fusion="bayes",
                active_model=result.active_model,
                selected_mode=result.mode,
                effective_mode=result.effective_mode,
            )
        return attrs


class ReturnReasonSensor(HRPPersonSensor):
    """Human readable explanation of the prediction."""

    _key_name = KEY_RETURN_REASON

    @property
    def native_value(self) -> str | None:
        """Return the reason text."""
        result = self.result
        return result.reason if result else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the raw reason parts."""
        attrs = super().extra_state_attributes
        if (result := self.result) is not None:
            attrs["parts"] = result.prediction.reason if result.prediction else {}
            attrs["active_model"] = result.active_model
        return attrs


class HouseReturnProbabilitySensor(HRPHouseEntity, SensorEntity):
    """Probability that someone is home within the horizon."""

    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_suggested_display_precision = 0

    def __init__(self, coordinator: HRPCoordinator) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, KEY_HOUSE_RETURN_PROBABILITY, ENTITY_ID_FORMAT)

    @property
    def native_value(self) -> float | None:
        """Return the house probability in percent (100 when occupied)."""
        house = self.house
        if house is None or house.probability is None:
            return None
        return round(house.probability * 100, 1)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return aggregate attributes."""
        return self.house_attributes()


class HouseNextReturnEtaSensor(HRPHouseEntity, SensorEntity):
    """Earliest ETA among away persons with p >= HOUSE_ETA_MIN_PROBABILITY."""

    _attr_device_class = SensorDeviceClass.TIMESTAMP

    def __init__(self, coordinator: HRPCoordinator) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, KEY_HOUSE_NEXT_RETURN_ETA, ENTITY_ID_FORMAT)

    @property
    def native_value(self) -> datetime | None:
        """Return the earliest ETA."""
        house = self.house
        return house.next_eta if house else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return aggregate attributes and whose ETA is shown."""
        attrs = self.house_attributes()
        if (house := self.house) is not None:
            attrs["eta_person"] = house.eta_person
        return attrs


def _arrival_at(house: HouseResult, q: float) -> datetime | None:
    """Time at which the first arrival has probability ``q`` (never before the next
    update, so the timestamp stays in the future while the house is empty)."""
    if house.arrival is None or house.arrival_now is None:
        return None
    minutes = house.arrival.quantile(q)
    if minutes is None:
        return None
    return _in_minutes(house.arrival_now, minutes)


def _in_minutes(now: datetime, minutes: float | None) -> datetime | None:
    if minutes is None:
        return None
    # to the nearest second: an announced time comes back as it was set
    at = now + timedelta(minutes=max(minutes, MIN_ARRIVAL_MINUTES))
    return (at + timedelta(microseconds=500_000)).replace(microsecond=0)


MIN_ARRIVAL_MINUTES = 2.0


def _distribution_attributes(
    dist: Any, now: datetime, quantile: float, mode: str, advisory: bool
) -> dict[str, Any]:
    """``quantile``, ``mode``, ``advisory``, and with a distribution its ``quantiles``
    (ISO timestamps), ``cdf`` and ``source`` (shared by the arrival sensors)."""
    attrs: dict[str, Any] = {"quantile": quantile, "mode": mode, "advisory": advisory}
    if dist is None or now is None:
        return attrs
    attrs["quantiles"] = {
        f"q{round(q * 100)}": _iso(_in_minutes(now, dist.quantile(q))) for q in QUANTILES
    }
    attrs["cdf"] = [[m, round(dist.cdf(m), 3)] for m in CDF_POINTS]
    attrs["source"] = dist.source
    return attrs


class PersonArrivalSensor(HRPPersonSensor):
    """The person's arrival home at the configured quantile (spec §4.11): the same
    distribution as the probability and the ETA (its q50), read like the house's next
    arrival. Unknown at home."""

    _key_name = KEY_ARRIVAL
    _attr_device_class = SensorDeviceClass.TIMESTAMP

    @property
    def native_value(self) -> datetime | None:
        result = self.result
        if result is None or result.arrival is None or result.arrival_now is None:
            return None
        return _in_minutes(
            result.arrival_now, result.arrival.quantile(self.coordinator.arrival_quantile)
        )

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        result = self.result
        if result is None:
            return {}
        return {
            **_distribution_attributes(
                result.arrival,
                result.arrival_now,
                self.coordinator.arrival_quantile,
                result.effective_mode,
                result.advisory,
            ),
            "state_unknown": result.state_unknown,
        }


class HouseNextArrivalSensor(HRPHouseEntity, SensorEntity):
    """Quantile ``arrival_quantile`` of the first arrival home (house empty)."""

    _attr_device_class = SensorDeviceClass.TIMESTAMP

    def __init__(self, coordinator: HRPCoordinator) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, KEY_HOUSE_NEXT_ARRIVAL, ENTITY_ID_FORMAT)

    @property
    def native_value(self) -> datetime | None:
        """Arrival time at the configured quantile; unknown with someone home or no data."""
        house = self.house
        return _arrival_at(house, house.arrival_quantile) if house else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Quantiles, CDF and per-person quantiles of the arrival distribution."""
        house = self.house
        if house is None:
            return {}
        attrs: dict[str, Any] = {
            "quantile": house.arrival_quantile,
            "mode": house.mode,
            "advisory": house.advisory,
        }
        dist, now = house.arrival, house.arrival_now
        if dist is None or now is None:
            return attrs
        attrs["quantiles"] = {f"q{round(q * 100)}": _iso(_arrival_at(house, q)) for q in QUANTILES}
        attrs["cdf"] = [[m, round(dist.cdf(m), 3)] for m in CDF_POINTS]
        attrs["source"] = dist.source
        attrs["persons"] = {
            pid: {
                f"q{round(q * 100)}": _iso(_in_minutes(now, pdist.quantile(q))) for q in (0.25, 0.5)
            }
            for pid, pdist in house.arrival_persons.items()
        }
        return attrs


def absence_class(q25_hours: float | None) -> str | None:
    """short (< 4 h) / day (4-14 h) / long (> 14 h), judged on the q25."""
    if q25_hours is None:
        return "long"
    if q25_hours < SHORT_ABSENCE_HOURS:
        return "short"
    return "day" if q25_hours <= LONG_ABSENCE_HOURS else "long"


class HouseExpectedAbsenceSensor(HRPHouseEntity, SensorEntity):
    """Median remaining time with the house empty (hours)."""

    _attr_device_class = SensorDeviceClass.DURATION
    _attr_native_unit_of_measurement = UnitOfTime.HOURS
    _attr_suggested_display_precision = 1

    def __init__(self, coordinator: HRPCoordinator) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, KEY_HOUSE_EXPECTED_ABSENCE, ENTITY_ID_FORMAT)

    def _hours(self, q: float) -> float | None:
        house = self.house
        if house is None or house.arrival is None:
            return None
        minutes = house.arrival.quantile(q)
        return round(minutes / 60.0, 2) if minutes is not None else None

    @property
    def native_value(self) -> float | None:
        """Median of the remaining empty time; unknown with someone home or no data."""
        return self._hours(0.5)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """q25 / q75 (hours), class and start of the empty period."""
        house = self.house
        if house is None or house.arrival is None:
            return {}
        q25 = self._hours(0.25)
        return {
            "q25": q25,
            "q75": self._hours(0.75),
            "absence_class": absence_class(q25),
            "empty_since": _iso(house.empty_since),
        }

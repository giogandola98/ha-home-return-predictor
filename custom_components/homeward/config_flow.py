"""Config flow (one entry per home zone), reconfigure, options and person subentries.

Entry version 2 (spec §4.10): ``data`` holds the home zone (also the unique ID),
``options`` the house settings (saved flat, shown in a Basic and an Advanced section)
and each person is a ``person`` subentry (unique ID = person entity ID) with the
person's own settings. Version 1 entries are migrated by ``async_migrate_entry``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryData,
    ConfigSubentryFlow,
    OptionsFlow,
    SubentryFlowResult,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import section
from homeassistant.helpers.selector import (
    BooleanSelector,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)

from .const import (
    CONF_ARRIVAL_QUANTILE,
    CONF_DAY_TYPE_CALENDARS,
    CONF_DAY_TYPE_INVERT,
    CONF_DAY_TYPE_SENSORS,
    CONF_GPS,
    CONF_HALF_LIFE_DAYS,
    CONF_HOLIDAY_CALENDAR,
    CONF_HOME_ZONE,
    CONF_HORIZON_MINUTES,
    CONF_MATURITY_THRESHOLD,
    CONF_PERSON,
    CONF_PERSONS,
    CONF_RETURN_THRESHOLD,
    CONF_SECTION_ADVANCED,
    CONF_SECTION_BASIC,
    CONF_SHORT_MEMORY_HALF_LIFE,
    CONF_TRIP_HOURS,
    CONF_UPDATE_INTERVAL_MINUTES,
    CONFIG_ENTRY_VERSION,
    DEFAULT_ARRIVAL_QUANTILE,
    DEFAULT_HOME_ZONE,
    DEFAULT_HORIZON_MINUTES,
    DEFAULT_MATURITY_THRESHOLD,
    DEFAULT_RETURN_THRESHOLD,
    DEFAULT_SHORT_MEMORY_HALF_LIFE,
    DEFAULT_TRIP_HOURS,
    DEFAULT_UPDATE_INTERVAL_MINUTES,
    DOMAIN,
    GPS_AUTO,
    GPS_MODES,
    NAME,
    SUBENTRY_PERSON,
)
from .legacy import async_import_legacy, legacy_entries

PERSONS_SELECTOR = EntitySelector(EntitySelectorConfig(domain="person", multiple=True))
ZONE_SELECTOR = EntitySelector(EntitySelectorConfig(domain="zone"))
CALENDARS_SELECTOR = EntitySelector(EntitySelectorConfig(domain="calendar", multiple=True))
SENSORS_SELECTOR = EntitySelector(EntitySelectorConfig(domain="binary_sensor", multiple=True))
GPS_SELECTOR = SelectSelector(
    SelectSelectorConfig(options=GPS_MODES, mode=SelectSelectorMode.LIST, translation_key="gps")
)

BASIC_KEYS = (
    CONF_HORIZON_MINUTES,
    CONF_RETURN_THRESHOLD,
    CONF_ARRIVAL_QUANTILE,
    CONF_DAY_TYPE_CALENDARS,
    CONF_DAY_TYPE_SENSORS,
    CONF_DAY_TYPE_INVERT,
)
ADVANCED_KEYS = (
    CONF_MATURITY_THRESHOLD,
    CONF_TRIP_HOURS,
    CONF_UPDATE_INTERVAL_MINUTES,
    CONF_SHORT_MEMORY_HALF_LIFE,
)
OPTION_DEFAULTS: dict[str, Any] = {
    CONF_HORIZON_MINUTES: DEFAULT_HORIZON_MINUTES,
    CONF_RETURN_THRESHOLD: DEFAULT_RETURN_THRESHOLD,
    CONF_ARRIVAL_QUANTILE: DEFAULT_ARRIVAL_QUANTILE,
    CONF_DAY_TYPE_INVERT: False,
    CONF_MATURITY_THRESHOLD: DEFAULT_MATURITY_THRESHOLD,
    CONF_TRIP_HOURS: DEFAULT_TRIP_HOURS,
    CONF_UPDATE_INTERVAL_MINUTES: DEFAULT_UPDATE_INTERVAL_MINUTES,
    CONF_SHORT_MEMORY_HALF_LIFE: DEFAULT_SHORT_MEMORY_HALF_LIFE,
}
# Keys of the person subentry besides the person itself
PERSON_KEYS = (
    CONF_GPS,
    CONF_DAY_TYPE_CALENDARS,
    CONF_DAY_TYPE_SENSORS,
    CONF_DAY_TYPE_INVERT,
    CONF_TRIP_HOURS,
)


def _number(minimum: float, maximum: float, step: float, unit: str | None = None) -> NumberSelector:
    config = NumberSelectorConfig(min=minimum, max=maximum, step=step, mode=NumberSelectorMode.BOX)
    if unit:
        config["unit_of_measurement"] = unit
    return NumberSelector(config)


def trip_hours_selector() -> NumberSelector:
    """Trip threshold, hours (house option and person override)."""
    return _number(6, 240, 1, "h")


def person_name(hass: HomeAssistant, person_id: str) -> str:
    """Friendly name of a person (the subentry title)."""
    state = hass.states.get(person_id)
    return state.name if state else person_id.split(".", 1)[1].replace("_", " ").title()


def person_subentry(hass: HomeAssistant, person_id: str) -> ConfigSubentryData:
    """A new person subentry with the default settings (GPS auto, house day types)."""
    return ConfigSubentryData(
        data={CONF_PERSON: person_id, CONF_GPS: GPS_AUTO},
        subentry_type=SUBENTRY_PERSON,
        title=person_name(hass, person_id),
        unique_id=person_id,
    )


def _person_settings_schema() -> vol.Schema:
    return vol.Schema(
        {
            vol.Required(CONF_GPS, default=GPS_AUTO): GPS_SELECTOR,
            vol.Optional(CONF_DAY_TYPE_CALENDARS): CALENDARS_SELECTOR,
            vol.Optional(CONF_DAY_TYPE_SENSORS): SENSORS_SELECTOR,
            vol.Optional(CONF_DAY_TYPE_INVERT): BooleanSelector(),
            vol.Optional(CONF_TRIP_HOURS): trip_hours_selector(),
        }
    )


class HomewardConfigFlow(ConfigFlow, domain=DOMAIN):
    """Set up one home zone and its persons."""

    VERSION = CONFIG_ENTRY_VERSION
    MINOR_VERSION = 1

    _legacy_declined = False

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Pick the home zone and the persons (one subentry each).

        While entries of the old name (``home_return_predictor``) are left, offer to
        import them first (:mod:`.legacy`)."""
        if user_input is None and not self._legacy_declined and legacy_entries(self.hass):
            return await self.async_step_legacy()
        errors: dict[str, str] = {}
        if user_input is not None:
            zone = user_input[CONF_HOME_ZONE]
            await self.async_set_unique_id(zone)
            self._abort_if_unique_id_configured()
            persons: list[str] = list(dict.fromkeys(user_input.get(CONF_PERSONS) or []))
            if not persons:
                errors[CONF_PERSONS] = "no_persons"
            else:
                title = (
                    NAME if zone == DEFAULT_HOME_ZONE else f"{NAME} {zone_name(self.hass, zone)}"
                )
                return self.async_create_entry(
                    title=title,
                    data={CONF_HOME_ZONE: zone},
                    subentries=[person_subentry(self.hass, pid) for pid in persons],
                )
        schema = vol.Schema(
            {
                vol.Required(CONF_PERSONS): PERSONS_SELECTOR,
                vol.Required(CONF_HOME_ZONE, default=DEFAULT_HOME_ZONE): ZONE_SELECTOR,
            }
        )
        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(schema, user_input),
            errors=errors,
        )

    async def async_step_legacy(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Import the old setup, or set up a new home."""
        return self.async_show_menu(
            step_id="legacy",
            menu_options=["import_legacy", "new_home"],
            description_placeholders={
                "homes": ", ".join(e.title for e in legacy_entries(self.hass))
            },
        )

    async def async_step_import_legacy(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Import the Home Return Predictor entries: settings, entities, learnt data."""
        imported = await async_import_legacy(self.hass)
        if not imported:
            return self.async_abort(reason="legacy_import_failed")
        return self.async_abort(
            reason="legacy_imported",
            description_placeholders={"homes": ", ".join(i.title for i in imported)},
        )

    async def async_step_new_home(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Set up a new home instead of importing."""
        self._legacy_declined = True
        return await self.async_step_user()

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Move the entry to another home zone (the learnt data is kept)."""
        entry = self._get_reconfigure_entry()
        if user_input is not None:
            zone = user_input[CONF_HOME_ZONE]
            if zone != entry.unique_id:
                await self.async_set_unique_id(zone)
                self._abort_if_unique_id_configured()
            # The update listener reloads the entry (data changed).
            return self.async_update_and_abort(
                entry, unique_id=zone, data_updates={CONF_HOME_ZONE: zone}
            )
        schema = vol.Schema({vol.Required(CONF_HOME_ZONE): ZONE_SELECTOR})
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                schema, {CONF_HOME_ZONE: entry.data.get(CONF_HOME_ZONE, DEFAULT_HOME_ZONE)}
            ),
        )

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """One subentry per person."""
        return {SUBENTRY_PERSON: PersonSubentryFlow}

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> HomewardOptionsFlow:
        """Return the options flow."""
        return HomewardOptionsFlow()


def zone_name(hass: HomeAssistant, zone_id: str) -> str:
    """Friendly name of a zone (the title of a second entry)."""
    state = hass.states.get(zone_id)
    return state.name if state else zone_id.split(".", 1)[1].replace("_", " ").title()


def current_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """The stored options with the defaults filled in (retired keys left out)."""
    current = dict(OPTION_DEFAULTS)
    current.update({k: v for k, v in options.items() if k in BASIC_KEYS or k in ADVANCED_KEYS})
    if CONF_DAY_TYPE_CALENDARS not in options and options.get(CONF_HOLIDAY_CALENDAR):
        current[CONF_DAY_TYPE_CALENDARS] = [options[CONF_HOLIDAY_CALENDAR]]
    return current


class HomewardOptionsFlow(OptionsFlow):
    """House settings: a Basic section and a collapsed Advanced one.

    Saved flat; the entry's update listener reloads the entry when they changed.
    """

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Manage options."""
        stored = self.config_entry.options
        if user_input is not None:
            data: dict[str, Any] = {}
            for name in (CONF_SECTION_BASIC, CONF_SECTION_ADVANCED):
                data.update(user_input.get(name) or {})
            # Other keys this form does not show are kept (e.g. the retired
            # challenger switch), except the retired half-life and the 0.7.0
            # holiday calendar (the calendars replace it).
            for key, value in stored.items():
                if (
                    key not in BASIC_KEYS
                    and key not in ADVANCED_KEYS
                    and key not in (CONF_HALF_LIFE_DAYS, CONF_HOLIDAY_CALENDAR, CONF_PERSONS)
                ):
                    data.setdefault(key, value)
            return self.async_create_entry(data=data)
        current = current_options(stored)
        schema = vol.Schema(
            {
                vol.Required(CONF_SECTION_BASIC): section(
                    vol.Schema(
                        {
                            vol.Required(CONF_HORIZON_MINUTES): _number(15, 360, 5, "min"),
                            vol.Required(CONF_RETURN_THRESHOLD): _number(0.05, 0.95, 0.05),
                            vol.Required(CONF_ARRIVAL_QUANTILE): _number(0.05, 0.95, 0.05),
                            vol.Optional(CONF_DAY_TYPE_CALENDARS): CALENDARS_SELECTOR,
                            vol.Optional(CONF_DAY_TYPE_SENSORS): SENSORS_SELECTOR,
                            vol.Optional(CONF_DAY_TYPE_INVERT): BooleanSelector(),
                        }
                    ),
                    {"collapsed": False},
                ),
                vol.Required(CONF_SECTION_ADVANCED): section(
                    vol.Schema(
                        {
                            vol.Required(CONF_MATURITY_THRESHOLD): _number(0.1, 0.95, 0.05),
                            vol.Required(CONF_TRIP_HOURS): trip_hours_selector(),
                            vol.Required(CONF_UPDATE_INTERVAL_MINUTES): _number(1, 30, 1, "min"),
                            vol.Required(CONF_SHORT_MEMORY_HALF_LIFE): _number(3, 365, 1, "d"),
                        }
                    ),
                    {"collapsed": True},
                ),
            }
        )
        suggested = {
            CONF_SECTION_BASIC: {k: current[k] for k in BASIC_KEYS if k in current},
            CONF_SECTION_ADVANCED: {k: current[k] for k in ADVANCED_KEYS if k in current},
        }
        return self.async_show_form(
            step_id="init", data_schema=self.add_suggested_values_to_schema(schema, suggested)
        )


class PersonSubentryFlow(ConfigSubentryFlow):
    """Add a person, or change a person's settings (the person itself is fixed)."""

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> SubentryFlowResult:
        """Add a person."""
        entry = self._get_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            person_id = user_input[CONF_PERSON]
            taken = {
                s.unique_id for s in entry.subentries.values() if s.subentry_type == SUBENTRY_PERSON
            }
            if person_id in taken:
                errors[CONF_PERSON] = "person_already_configured"
            else:
                return self.async_create_entry(
                    title=person_name(self.hass, person_id),
                    data=_person_data(person_id, user_input),
                    unique_id=person_id,
                )
        schema = vol.Schema(
            {
                vol.Required(CONF_PERSON): EntitySelector(EntitySelectorConfig(domain="person")),
                **_person_settings_schema().schema,
            }
        )
        return self.async_show_form(
            step_id="user",
            data_schema=self.add_suggested_values_to_schema(schema, user_input),
            errors=errors,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Change a person's settings (that person's model reloads, nobody else's)."""
        entry = self._get_entry()
        subentry = self._get_reconfigure_subentry()
        if user_input is not None:
            return self.async_update_and_abort(
                entry, subentry, data=_person_data(subentry.data[CONF_PERSON], user_input)
            )
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                _person_settings_schema(), dict(subentry.data)
            ),
            description_placeholders={"person": subentry.title},
        )


def _person_data(person_id: str, user_input: Mapping[str, Any]) -> dict[str, Any]:
    """Subentry data: the person and the settings given (empty ones left out)."""
    data: dict[str, Any] = {CONF_PERSON: person_id, CONF_GPS: user_input.get(CONF_GPS, GPS_AUTO)}
    for key in PERSON_KEYS:
        value = user_input.get(key)
        if key == CONF_GPS or value in (None, [], False):
            continue
        data[key] = value
    return data

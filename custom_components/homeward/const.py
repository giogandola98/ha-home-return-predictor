"""Constants for Homeward."""

from __future__ import annotations

from typing import Final

DOMAIN: Final = "homeward"
NAME: Final = "Homeward"

# Config entry (version 2: one entry per home zone, one ``person`` subentry per person)
CONFIG_ENTRY_VERSION: Final = 2
CONF_HOME_ZONE: Final = "home_zone"  # entry data; the zone is the entry's unique ID
DEFAULT_HOME_ZONE: Final = "zone.home"
# Version 1 kept the person list in the data (and the options, which won): migrated
# to subentries (``async_migrate_entry``); the setup form still asks for a list.
CONF_PERSONS: Final = "persons"

# Person subentry (unique ID = person entity ID)
SUBENTRY_PERSON: Final = "person"
CONF_PERSON: Final = "person"
CONF_GPS: Final = "gps"  # auto: the person's GPS fixes are used; off: never
GPS_AUTO: Final = "auto"
GPS_OFF: Final = "off"
GPS_MODES: Final = [GPS_AUTO, GPS_OFF]
# Personal day-type sources (OR-ed with the house's) and trip threshold override use
# the option keys below in the subentry data.

# Options, saved flat; the form shows them in two sections
CONF_SECTION_BASIC: Final = "basic"
CONF_SECTION_ADVANCED: Final = "advanced"

# Options
CONF_RETURN_THRESHOLD: Final = "return_threshold"
CONF_MATURITY_THRESHOLD: Final = "maturity_threshold"
CONF_HORIZON_MINUTES: Final = "horizon_minutes"
# Retired (D6): no longer shown, dropped by the entry migration, ignored if stored.
CONF_HALF_LIFE_DAYS: Final = "half_life_days"
CONF_TRIP_HOURS: Final = "trip_hours"  # absences longer than this are trips
CONF_SHORT_MEMORY_HALF_LIFE: Final = "short_memory_half_life_days"  # observed days
CONF_UPDATE_INTERVAL_MINUTES: Final = "update_interval_minutes"
CONF_HOLIDAY_CALENDAR: Final = "holiday_calendar"  # 0.7.0 and older: one calendar.*
# Day-type sources of the house (spec §4.5), OR-ed: a calendar.* with an event now, or a
# workday-style binary_sensor.* that is off (on, when inverted), makes the day rest.
# A stored holiday_calendar counts as one of the calendars until the options are saved.
CONF_DAY_TYPE_CALENDARS: Final = "day_type_calendars"
CONF_DAY_TYPE_SENSORS: Final = "day_type_sensors"
CONF_DAY_TYPE_INVERT: Final = "day_type_sensors_inverted"
# Retired challenger option: no longer shown; a stored value is read and kept.
CONF_ENABLE_CHALLENGER: Final = "enable_sklearn_challenger"
# Quantile of the first arrival published by sensor.house_next_arrival: preheating
# ``L`` minutes before it is the cost rule "P(arrival <= now + L) >= quantile".
CONF_ARRIVAL_QUANTILE: Final = "arrival_quantile"

DEFAULT_RETURN_THRESHOLD: Final = 0.6
DEFAULT_MATURITY_THRESHOLD: Final = 0.7
DEFAULT_HORIZON_MINUTES: Final = 90
DEFAULT_TRIP_HOURS: Final = 36
DEFAULT_SHORT_MEMORY_HALF_LIFE: Final = 30
DEFAULT_UPDATE_INTERVAL_MINUTES: Final = 2
DEFAULT_ARRIVAL_QUANTILE: Final = 0.25
# Expected absence classes (hours, judged on the q25 of the remaining empty time)
SHORT_ABSENCE_HOURS: Final = 4.0
LONG_ABSENCE_HOURS: Final = 14.0
MATURITY_HYSTERESIS: Final = 0.1
# Mirrored by hrp_core.model.OFF_HYSTERESIS (maturity alarm runs): keep them equal.
RETURNING_OFF_HYSTERESIS: Final = 0.05  # returning stays on until p < threshold - this
HOUSE_ETA_MIN_PROBABILITY: Final = 0.25  # away persons considered for the house ETA

DEFAULT_ACTIVE_MODEL: Final = "ensemble"

# Modes
MODE_AUTO: Final = "auto"
MODE_LEARNING: Final = "learning"
MODE_LIVE: Final = "live"
MODES: Final = [MODE_AUTO, MODE_LEARNING, MODE_LIVE]

# Event
EVENT_RETURN_DETECTED: Final = f"{DOMAIN}_return_detected"
# The same event under the name of Home Return Predictor (until 0.10), for the automations
# written then; fired beside the new one until 2.0.
LEGACY_EVENT_RETURN_DETECTED: Final = "home_return_predictor_return_detected"
EVENT_REARM_MINUTES: Final = 30  # below the threshold this long -> the event fires again

# Services
SERVICE_RETRAIN: Final = "retrain"
SERVICE_RESET: Final = "reset"
SERVICE_EXPORT_DIAGNOSTICS: Final = "export_diagnostics"
SERVICE_EXCLUDE_ABSENCES: Final = "exclude_absences"
SERVICE_INCLUDE_ABSENCES: Final = "include_absences"

# Storage
STORAGE_VERSION: Final = 2  # major; 2 = document schema v3 (spec §4.3)
STORAGE_KEY_PREFIX: Final = DOMAIN

# Entity keys (translation_key == key; unique_id = f"{entry_id}_{person_slug}_{key}")
# hass.data key: entry ids whose config entry was migrated 1 -> 2 by this start
MIGRATED_ENTRIES: Final = f"{DOMAIN}_migrated_entries"

KEY_RETURNING: Final = "returning"
KEY_RETURN_PROBABILITY: Final = "return_probability"
KEY_RETURN_ETA: Final = "return_eta"
KEY_MODEL_MATURITY: Final = "model_maturity"
KEY_RETURN_REASON: Final = "return_reason"
KEY_MODE: Final = "mode"
KEY_ON_TRIP: Final = "on_trip"
KEY_ARRIVAL: Final = "arrival"  # the person's arrival at the arrival quantile
KEY_HOUSE_RETURN_PROBABILITY: Final = "house_return_probability"
KEY_HOUSE_NEXT_RETURN_ETA: Final = "house_next_return_eta"
KEY_HOUSE_SOMEONE_RETURNING: Final = "house_someone_returning"
KEY_HOUSE_NEXT_ARRIVAL: Final = "house_next_arrival"
KEY_HOUSE_EXPECTED_ABSENCE: Final = "house_expected_absence"
KEY_HOUSE_EXPECTED_RETURN: Final = "house_expected_return"  # datetime, set by the user
HOUSE_DEVICE_SLUG: Final = "house"

# Recorder bootstrap
HISTORY_DAYS: Final = 120
HISTORY_CHUNK_DAYS: Final = 7  # recorder query window (bounds memory)
HISTORY_FIX_MIN_INTERVAL_S: Final = 60  # history fixes downsampled to 1 per minute

# Runtime tuning
SAVE_DELAY_SECONDS: Final = 600  # coalesce saves; final write on unload / HA stop
FIX_WINDOW_MINUTES: Final = 30
MAX_FIX_ACCURACY_M: Final = 250.0
DIAGNOSTICS_SCORE_RECORDS: Final = 60  # the maturity window

# Service fields
ATTR_PERSON: Final = "person"
ATTR_START: Final = "start"
ATTR_END: Final = "end"

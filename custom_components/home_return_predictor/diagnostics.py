"""Diagnostics support (spec §4.11): configuration, counts, maturity inputs, the
reliability table, ensemble weights, GPS cell intercepts, the score records, and the
Phase 5 state (day types, on trip, the announced return, exclusions, the timing
calibration, the person subentries).

Privacy: no coordinate is included (keys named ``latitude``/``longitude`` are dropped
wherever they occur), the person subentry titles (friendly names) are redacted, and
entity ids are kept only where they say what is configured (the persons, the home
zone, the day-type sources); the trackers are counted, not listed.
"""

from __future__ import annotations

import base64
import math
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any

from homeassistant.components.diagnostics import REDACTED
from homeassistant.const import CONF_LATITUDE, CONF_LONGITUDE
from homeassistant.core import HomeAssistant

from .const import (
    CONFIG_ENTRY_VERSION,
    DIAGNOSTICS_SCORE_RECORDS,
    MIGRATED_ENTRIES,
    STORAGE_VERSION,
    SUBENTRY_PERSON,
)
from .coordinator import HRPConfigEntry
from .hrp_core.base import Prediction
from .hrp_core.gps_calibration import calibrations_from_dict
from .hrp_core.model import MISSING

TO_DROP = {CONF_LATITUDE, CONF_LONGITUDE}  # never shown, not even as redacted keys
TO_REDACT = {"title", "friendly_name", "name"}  # friendly names of the persons


def _scrub(node: Any) -> Any:
    """``node`` without coordinate keys and with the name keys redacted (recursive)."""
    if isinstance(node, dict):
        return {
            key: REDACTED if key in TO_REDACT and node[key] is not None else _scrub(value)
            for key, value in node.items()
            if key not in TO_DROP
        }
    if isinstance(node, list | tuple):
        return [_scrub(value) for value in node]
    return node


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _record(rec: Any) -> dict[str, Any]:
    """One score record without its bytes (landmark counts and Brier sums only)."""
    return {
        "left_at": datetime.fromtimestamp(rec.index, UTC).isoformat(),
        "landmarks": rec.n,
        "habit_brier": round(rec.habit_brier, 4),
        "baseline_brier": round(rec.base_brier, 4),
        "served": rec.served is not None,
    }


def _cells(block: Any) -> dict[str, dict[str, Any]]:
    """Per GPS cell: the intercept ``b``, its odds factor and the observations kept."""
    return {
        cell: {
            "b": round(cal.intercept(), 3),
            "lr": round(math.exp(cal.intercept()), 2),
            "n": len(cal),
        }
        for cell, cal in calibrations_from_dict(block).items()
    }


def _sampled(block: Any) -> int:
    """Landmarks sampled so far in the absence in progress."""
    if not isinstance(block, dict):
        return 0
    try:
        data = base64.b64decode(block.get("p") or "")
    except (TypeError, ValueError):
        return 0
    return sum(1 for b in data if b != MISSING)


def _prediction(prediction: Prediction) -> dict[str, Any]:
    """The prediction without its full distribution (a few quantiles instead)."""
    dist = prediction.distribution
    out = asdict(replace(prediction, distribution=None))
    del out["distribution"]
    quantiles = None
    if dist is not None:
        quantiles = {}
        for q in (0.1, 0.25, 0.5, 0.75, 0.9):
            value = dist.quantile(q)
            quantiles[str(q)] = round(value, 1) if value is not None else None
    out["distribution_quantiles"] = quantiles
    return out


def _subentries(entry: HRPConfigEntry) -> dict[str, dict[str, Any]]:
    """The person subentries by person entity id (title redacted by ``_scrub``)."""
    out: dict[str, dict[str, Any]] = {}
    for subentry in entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_PERSON:
            continue
        person = str(subentry.data.get("person", ""))
        out[person] = {
            "subentry_id": subentry.subentry_id,
            "title": subentry.title,
            "data": dict(subentry.data),
        }
    return out


def _sources(hass: HomeAssistant, calendars: Any, sensors: Any) -> dict[str, str | None]:
    """The day-type sources and their state now (``on`` calendar: an event is on)."""
    out: dict[str, str | None] = {}
    for entity_id in [*(calendars or ()), *(sensors or ())]:
        state = hass.states.get(entity_id)
        out[entity_id] = state.state if state is not None else None
    return out


async def _migration(
    hass: HomeAssistant, entry: HRPConfigEntry, coordinator: Any
) -> dict[str, Any]:
    """The migration log: the store migration of this start (version from/to, the
    backup written, the warnings), the backups on disk, the config entry migration
    1 -> 2, and the persons whose stored data was unreadable."""
    storage = coordinator.storage
    migrated = storage.migration
    backups = await storage.async_backups()
    return {
        "store": {
            "version": STORAGE_VERSION,
            "schema": 3,
            "migrated_this_start": migrated is not None,
            "from_version": migrated["from_version"] if migrated else None,
            "to_version": migrated["to_version"] if migrated else None,
            "backup_written": migrated["backup"] if migrated else None,
            "warnings": list(migrated["warnings"]) if migrated else [],
            "backup_present": bool(backups),
            "backups": len(backups),
        },
        "config_entry": {
            "version": entry.version,
            "minor_version": entry.minor_version,
            "v1_to_v2_done": entry.version >= CONFIG_ENTRY_VERSION,
            "migrated_this_start": entry.entry_id in hass.data.get(MIGRATED_ENTRIES, ()),
        },
        "quarantined_persons": len(coordinator.quarantined),
    }


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: HRPConfigEntry
) -> dict[str, Any]:
    """Return diagnostics for a config entry."""
    coordinator = entry.runtime_data
    data = coordinator.data
    subentries = _subentries(entry)
    persons: dict[str, Any] = {}
    person_sources: dict[str, Any] = {}
    for person_id, runtime in coordinator.persons.items():
        result = data.persons.get(person_id) if data else None
        prediction = coordinator.last_predictions.get(person_id)
        records = await coordinator.async_score_records(person_id)
        model = await coordinator.async_model_diagnostics(person_id)
        episodes = await coordinator.async_episode_counts(person_id)
        snapshot = runtime.snapshot or {}
        gps = snapshot.get("gps") or {}
        config = coordinator.person_configs.get(person_id)
        if config is not None:
            person_sources[person_id] = {
                "sources": _sources(hass, config.calendars, config.sensors),
                "inverted": config.inverted,
            }
        on_trip = None
        if prediction is not None and not prediction.is_home:
            on_trip = bool(prediction.reason.get("on_trip"))
        persons[person_id] = {
            "mode": runtime.mode,
            "effective_mode": runtime.effective_mode,
            "is_home": runtime.is_home,
            "left_at": runtime.left_at,
            "trackers": len(runtime.trackers),
            "recent_fixes": len(runtime.fixes),
            "episodes": episodes,
            "event_left_at": runtime.event_left_at,
            "maturity": asdict(result.maturity) if result else None,
            "reliability": model["reliability"],
            "returning": result.returning if result else None,
            "on_trip": on_trip,
            "reason": result.reason if result else None,
            "active_model": result.active_model if result else None,
            "last_prediction": _prediction(prediction) if prediction else None,
            "ensemble_weights": (snapshot.get("ensemble") or {}).get("w"),
            "score_records": [_record(r) for r in records[-DIAGNOSTICS_SCORE_RECORDS:]],
            "timing_calibration": await coordinator.async_timing_calibration(person_id),
            "day_types": model["day_types"],
            "rest_day_now": coordinator.is_rest_day(person_id),
            "exclusions": {
                "excluded_absences": episodes.get("x", 0),
                "set_aside_records": model["set_aside_records"],
                "co_arrival_shift": list(coordinator.co_arrival_shift(person_id)),
            },
            "open_landmarks": _sampled(snapshot.get("open")),
            "gps_calibration": {
                "cells": _cells(gps.get("cells")),
                "pending": len(gps.get("pending") or []),
            },
            "subentry": {
                **subentries.get(person_id, {}),
                "config": asdict(config) if config is not None else None,
            },
        }
    house = data.house if data else None
    return _scrub(
        {
            "entry": {
                "version": entry.version,
                "minor_version": entry.minor_version,
                "data": dict(entry.data),
                "options": dict(entry.options),
                "subentries": len(subentries),
            },
            "migration": await _migration(hass, entry, coordinator),
            "home_zone": coordinator.home_zone_id,
            "storage_schema": 3,
            "persons": persons,
            "house": asdict(house) if house else None,
            "announced_return": {
                "value": _iso(coordinator.announced_return),
                "set_at": _iso(coordinator.announced_set_at),
                "armed_at": _iso(coordinator.announced_armed_at),
                # the house distribution follows it (house empty, time ahead)
                "in_force": house is not None and house.announced is not None,
            },
            "day_type_sources": {
                "house": {
                    "sources": _sources(
                        hass, coordinator.day_type_calendars, coordinator.day_type_sensors
                    ),
                    "inverted": coordinator.day_type_inverted,
                    "rest_day_now": coordinator.is_rest_day(),
                },
                "persons": person_sources,
            },
            "co_arrival": {
                "joint": coordinator.co_arrival.joint,
                "total": coordinator.co_arrival.total,
                "rho": round(coordinator.co_arrival.rho(), 3),
            },
        }
    )

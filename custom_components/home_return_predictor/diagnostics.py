"""Diagnostics support (schema v3: counts, maturity inputs, score records; no coordinates)."""

from __future__ import annotations

import base64
import math
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.const import CONF_LATITUDE, CONF_LONGITUDE
from homeassistant.core import HomeAssistant

from .const import DIAGNOSTICS_SCORE_RECORDS
from .coordinator import HRPConfigEntry
from .hrp_core.base import Prediction
from .hrp_core.gps_calibration import calibrations_from_dict
from .hrp_core.model import MISSING

TO_REDACT = {CONF_LATITUDE, CONF_LONGITUDE}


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


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: HRPConfigEntry
) -> dict[str, Any]:
    """Return diagnostics for a config entry."""
    coordinator = entry.runtime_data
    data = coordinator.data
    persons: dict[str, Any] = {}
    for person_id, runtime in coordinator.persons.items():
        result = data.persons.get(person_id) if data else None
        prediction = coordinator.last_predictions.get(person_id)
        records = await coordinator.async_score_records(person_id)
        snapshot = runtime.snapshot or {}
        gps = snapshot.get("gps") or {}
        persons[person_id] = {
            "mode": runtime.mode,
            "effective_mode": runtime.effective_mode,
            "is_home": runtime.is_home,
            "left_at": runtime.left_at,
            "trackers": list(runtime.trackers),
            "recent_fixes": len(runtime.fixes),
            "episodes": await coordinator.async_episode_counts(person_id),
            "event_left_at": runtime.event_left_at,
            "maturity": asdict(result.maturity) if result else None,
            "returning": result.returning if result else None,
            "reason": result.reason if result else None,
            "active_model": result.active_model if result else None,
            "last_prediction": _prediction(prediction) if prediction else None,
            "ensemble_weights": (snapshot.get("ensemble") or {}).get("w"),
            "score_records": [_record(r) for r in records[-DIAGNOSTICS_SCORE_RECORDS:]],
            "timing_calibration": await coordinator.async_timing_calibration(person_id),
            "open_landmarks": _sampled(snapshot.get("open")),
            "gps_calibration": {
                "cells": _cells(gps.get("cells")),
                "pending": len(gps.get("pending") or []),
            },
        }
    return async_redact_data(
        {
            "entry": {
                "version": entry.version,
                "data": dict(entry.data),
                "options": dict(entry.options),
                # the person subentries (spec §4.10), as read
                "persons": {
                    pid: asdict(config) for pid, config in coordinator.person_configs.items()
                },
            },
            "home_zone": coordinator.home_zone_id,
            "storage_schema": 3,
            "persons": persons,
            "house": asdict(data.house) if data else None,
            "co_arrival": {
                "joint": coordinator.co_arrival.joint,
                "total": coordinator.co_arrival.total,
                "rho": round(coordinator.co_arrival.rho(), 3),
            },
        },
        TO_REDACT,
    )

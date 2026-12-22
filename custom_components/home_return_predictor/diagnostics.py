"""Diagnostics support (schema v3: counts, maturity inputs, score records; no coordinates)."""

from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.const import CONF_LATITUDE, CONF_LONGITUDE
from homeassistant.core import HomeAssistant

from .const import DIAGNOSTICS_SCORE_RECORDS
from .coordinator import HRPConfigEntry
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


def _sampled(block: Any) -> int:
    """Landmarks sampled so far in the absence in progress."""
    if not isinstance(block, dict):
        return 0
    try:
        data = base64.b64decode(block.get("p") or "")
    except (TypeError, ValueError):
        return 0
    return sum(1 for b in data if b != MISSING)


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
            "last_prediction": asdict(prediction) if prediction else None,
            "score_records": [_record(r) for r in records[-DIAGNOSTICS_SCORE_RECORDS:]],
            "open_landmarks": _sampled(snapshot.get("open")),
            "gps_calibration": {
                "counts": gps.get("lr"),
                "pending": len(gps.get("pending") or []),
            },
        }
    return async_redact_data(
        {
            "entry": {"data": dict(entry.data), "options": dict(entry.options)},
            "home_zone": coordinator.home_zone_id,
            "storage_schema": 3,
            "persons": persons,
            "house": asdict(data.house) if data else None,
        },
        TO_REDACT,
    )

"""Stored state v1 (v0.4, document ``schema`` 1) -> schema v3 (spec §4.3).

Migration (:func:`migrate_document`, called once from ``HRPStore``):

- ``episodes`` (kind ``e``) and ``trips`` (kind ``t``) of the v0.4 model merge into
  one :class:`~.episodes.EpisodeStore` (column arrays), source ``m``. Timestamps are
  kept at the schema's whole-second resolution.
- ``dt`` (day type of the departure day): ``r`` when the departure's local weekday
  is Saturday/Sunday or when the stored ``is_holiday`` flag (taken from the
  configured holiday calendar by v0.4) is set, else ``w``. The day-type sources of
  Phase 5 can re-stamp it later.
- ``mode``, ``is_home``, ``left_at``, ``event_left_at`` and ``bootstrapped`` are
  carried over (presence timestamps as epoch seconds, sub-second part kept).
- The prediction log and the GPS calibration counts are dropped (a warning says
  how many log entries). The v0.4 model's presence state (absence start, its
  holiday flag, the arrival waiting for the home-blip rule) becomes the person's
  ``absence`` block (see ``model.PersonModel``). No ``scores`` block: the habit
  replay rebuilds the score records at the first load.
- A person whose block or model is unreadable gets a warning and an empty person
  (``bootstrapped`` false so the recorder history is read again); the others are
  unaffected. Every stored person is migrated, configured or not.

Standard library only.
"""

from __future__ import annotations

from datetime import UTC, datetime, tzinfo
from typing import Any

from .daytype import day_type
from .episodes import MAX_EPISODES, EpisodeStore
from .types import Episode, EpisodeSource

SCHEMA_V3 = 3


# ----------------------------------------------------------------------- helpers


def _parse_iso(value: Any) -> datetime | None:
    """Aware datetime of an ISO string; None for None/empty; ValueError otherwise."""
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(f"not a timestamp: {value!r}")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"naive timestamp: {value!r}")
    return parsed


def to_epoch(value: datetime | None) -> float | int | None:
    """Epoch seconds; an int when whole (the usual JSON shape), else a float."""
    if value is None:
        return None
    seconds = value.timestamp()
    return int(seconds) if seconds.is_integer() else seconds


def from_epoch(value: Any) -> datetime | None:
    if value is None or isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return datetime.fromtimestamp(value, UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _iso_epoch(value: Any) -> float | int | None:
    """ISO string -> epoch seconds; None when unreadable."""
    try:
        return to_epoch(_parse_iso(value))
    except ValueError:
        return None


def _model_episodes(
    model: dict[str, Any], tz: tzinfo | None, source: EpisodeSource
) -> tuple[list[Episode], int]:
    """Episodes (``e``) and trips (``t``) of a v0.4 model dict; also the unreadable count."""
    out: list[Episode] = []
    bad = 0
    for key, kind in (("episodes", "e"), ("trips", "t")):
        items = model.get(key) or []
        if not isinstance(items, list):
            bad += 1
            continue
        for item in items:
            try:
                left = _parse_iso(item["left_at"])
                returned = _parse_iso(item["returned_at"])
                if left is None or returned is None:
                    raise ValueError("missing timestamp")
                holiday = bool(item.get("is_holiday", False))
                out.append(Episode(left, returned, kind, day_type(left, tz, holiday), source))
            except (KeyError, TypeError, ValueError, AttributeError):
                bad += 1
    return out, bad


def _log_entries(model: dict[str, Any]) -> int:
    """Number of prediction log entries (resolved + pending) of a v0.4 model dict."""
    log = model.get("log")
    if not isinstance(log, dict):
        return 0
    total = 0
    for part in ("resolved", "pending"):
        entries = log.get(part)
        if isinstance(entries, list):
            total += len(entries)
        elif isinstance(entries, dict) and isinstance(entries.get("ts"), list):
            total += len(entries["ts"])
    return total


def absence_state(model: dict[str, Any]) -> dict[str, Any]:
    """``absence`` block (``PersonModel``) from the presence state of a v0.4 model dict."""

    def whole(value: Any) -> int | None:
        epoch = _iso_epoch(value)
        return int(epoch) if epoch is not None else None

    arrival = model.get("arrival")
    packed = None
    if isinstance(arrival, list | tuple) and len(arrival) == 3:
        arrived, left = whole(arrival[0]), whole(arrival[1])
        if arrived is not None and left is not None:
            packed = [arrived, left, bool(arrival[2])]
    is_home = model.get("is_home")
    return {
        "is_home": is_home if isinstance(is_home, bool) else None,
        "since": whole(model.get("away_since")),
        "holiday": bool(model.get("away_is_holiday", False)),
        "arrival": packed,
    }


def person_block(
    *,
    mode: Any,
    is_home: bool | None,
    left_at: float | int | None,
    event_left_at: float | int | None,
    bootstrapped: bool,
    model: dict[str, Any],
) -> dict[str, Any]:
    """One schema-v3 person block (spec §4.3): runtime fields + ``PersonModel.to_dict()``."""
    return {
        "mode": mode,
        "presence": {"is_home": is_home, "left_at": left_at, "event_left_at": event_left_at},
        "bootstrapped": bootstrapped,
        **model,
    }


# --------------------------------------------------------------------- migration


def migrate_person(
    v1: Any,
    tz: tzinfo | None,
    warnings: list[str] | None = None,
    *,
    person_id: str = "person",
) -> dict[str, Any]:
    """Schema-v3 block of one v1 person; problems are appended to ``warnings``."""
    warns: list[str] = warnings if warnings is not None else []
    if not isinstance(v1, dict):
        warns.append(f"{person_id}: unreadable stored person ({type(v1).__name__}); reset")
        v1 = {}
    presence: dict[str, Any] = {}
    for key in ("left_at", "event_left_at"):
        raw = v1.get(key)
        presence[key] = _iso_epoch(raw)
        if presence[key] is None and raw not in (None, ""):
            warns.append(f"{person_id}: unreadable {key} {raw!r} dropped")
    is_home = v1.get("is_home")
    bootstrapped = bool(v1.get("bootstrapped", False))

    model = v1.get("model")
    episodes: list[Episode] = []
    absence: dict[str, Any] = absence_state({})
    if model is None or model == {}:
        bootstrapped = False  # v0.4 bootstraps a person without a stored model
    elif not isinstance(model, dict):
        warns.append(
            f"{person_id}: stored model is not a dict ({type(model).__name__}); "
            "migrated as an empty person, history will be read again"
        )
        bootstrapped = False
    else:
        episodes, bad = _model_episodes(model, tz, "m")
        if bad:
            warns.append(f"{person_id}: skipped {bad} unreadable stored episodes")
        if len(episodes) > MAX_EPISODES:
            warns.append(
                f"{person_id}: {len(episodes) - MAX_EPISODES} oldest episodes beyond the "
                f"cap of {MAX_EPISODES} dropped"
            )
        dropped = _log_entries(model)
        if dropped or model.get("calibrator"):
            warns.append(
                f"{person_id}: dropped {dropped} prediction log entries and the GPS "
                "calibration counts (not carried over to schema v3)"
            )
        absence = absence_state(model)

    return person_block(
        mode=v1.get("mode"),
        is_home=is_home if isinstance(is_home, bool) else None,
        left_at=presence["left_at"],
        event_left_at=presence["event_left_at"],
        bootstrapped=bootstrapped,
        model={"episodes": EpisodeStore(episodes).to_columns(), "absence": absence},
    )


def migrate_document(v1: Any, tz: tzinfo | None) -> tuple[dict[str, Any], list[str]]:
    """Schema-1 document -> (schema-v3 document, warnings)."""
    warnings: list[str] = []
    persons = v1.get("persons") if isinstance(v1, dict) else None
    if not isinstance(persons, dict):
        if v1 is not None:
            warnings.append("unreadable stored document; starting empty")
        persons = {}
    out = {
        pid: migrate_person(block, tz, warnings, person_id=str(pid))
        for pid, block in persons.items()
    }
    return {"schema": SCHEMA_V3, "persons": out}, warnings

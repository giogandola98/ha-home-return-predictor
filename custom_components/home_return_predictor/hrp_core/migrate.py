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
  how many log entries).
- A person whose block or model is unreadable gets a warning and an empty person
  (``bootstrapped`` false so the recorder history is read again); the others are
  unaffected. Every stored person is migrated, configured or not.

Interim adapter (TODO(Task 9): remove): until ``PersonModel`` replaces the v0.4
``KernelBayesReturnModel``, the coordinator rebuilds the v0.4 model dict from a v3
person (:func:`legacy_model_dict`) and writes the model's episode lists back into
the episode columns (:func:`sync_episode_columns`). The transient v0.4 presence
state (absence start, pending arrival for the home-blip rule) lives in the
person's ``legacy`` block so a restart keeps it.

Standard library only.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import UTC, datetime, tzinfo
from typing import Any

from .episodes import MAX_EPISODES, MERGE_TOLERANCE, EpisodeStore
from .types import DayType, Episode, EpisodeSource

SCHEMA_V3 = 3
LEGACY_KEY = "legacy"  # TODO(Task 9): remove (v0.4 runtime bridge)
_LEGACY_STATE_VERSION = 2  # KernelBayesReturnModel.STATE_VERSION


def day_type(left_at: datetime, tz: tzinfo | None, is_holiday: bool = False) -> DayType:
    """``r`` (rest) on a local Saturday/Sunday or a holiday, else ``w`` (work)."""
    local = left_at.astimezone(tz) if tz is not None else left_at
    return "r" if is_holiday or local.weekday() >= 5 else "w"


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


def _epoch_iso(value: Any) -> str | None:
    parsed = from_epoch(value)
    return parsed.isoformat() if parsed is not None else None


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


def legacy_state(model: dict[str, Any]) -> dict[str, Any]:
    """Transient presence state of a v0.4 model dict (TODO(Task 9): remove)."""
    arrival = model.get("arrival")
    packed = None
    if isinstance(arrival, list | tuple) and len(arrival) == 3:
        arrived, left = _iso_epoch(arrival[0]), _iso_epoch(arrival[1])
        if arrived is not None and left is not None:
            packed = [arrived, left, bool(arrival[2])]
    is_home = model.get("is_home")
    return {
        "is_home": is_home if isinstance(is_home, bool) else None,
        "away_since": _iso_epoch(model.get("away_since")),
        "away_is_holiday": bool(model.get("away_is_holiday", False)),
        "arrival": packed,
    }


def person_block(
    *,
    mode: Any,
    is_home: bool | None,
    left_at: float | int | None,
    event_left_at: float | int | None,
    bootstrapped: bool,
    episodes: dict[str, Any],
    legacy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One schema-v3 person block (spec §4.3) plus the interim ``legacy`` block."""
    block: dict[str, Any] = {
        "mode": mode,
        "presence": {"is_home": is_home, "left_at": left_at, "event_left_at": event_left_at},
        "bootstrapped": bootstrapped,
        "episodes": episodes,
    }
    if legacy is not None:
        block[LEGACY_KEY] = legacy
    return block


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
    legacy: dict[str, Any] = legacy_state({})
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
        legacy = legacy_state(model)

    return person_block(
        mode=v1.get("mode"),
        is_home=is_home if isinstance(is_home, bool) else None,
        left_at=presence["left_at"],
        event_left_at=presence["event_left_at"],
        bootstrapped=bootstrapped,
        episodes=EpisodeStore(episodes).to_columns(),
        legacy=legacy,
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


# ------------------------------------------------- interim v0.4 runtime adapter
# TODO(Task 9): remove everything below together with bayes_model.py.


def legacy_model_dict(v3_person: dict[str, Any], tz: tzinfo | None = None) -> dict[str, Any]:
    """v0.4 ``KernelBayesReturnModel.to_dict()`` shape rebuilt from a v3 person.

    ``e`` -> episodes, ``t`` -> trips, ``x`` skipped; empty prediction log and
    default GPS calibration (both absent). Weekday in ``tz`` (UTC when None); the
    holiday flag is ``dt == "r"`` on a Monday-Friday departure. Unreadable
    columns give empty lists. TODO(Task 9): remove.
    """
    try:
        store = EpisodeStore.from_columns(v3_person.get("episodes"))
    except ValueError:
        store = EpisodeStore()
    lists: dict[str, list[dict[str, Any]]] = {"e": [], "t": []}
    for ep in store.all():
        if ep.kind not in lists:
            continue
        weekday = ep.left_at.astimezone(tz or UTC).weekday()
        lists[ep.kind].append(
            {
                "left_at": ep.left_at.isoformat(),
                "returned_at": ep.returned_at.isoformat(),
                "weekday": weekday,
                "is_holiday": ep.day_type == "r" and weekday < 5,
            }
        )
    legacy = v3_person.get(LEGACY_KEY)
    if not isinstance(legacy, dict):  # derive from the presence block
        presence = v3_person.get("presence") or {}
        is_home = presence.get("is_home")
        legacy = {
            "is_home": is_home,
            "away_since": presence.get("left_at") if is_home is False else None,
        }
    arrival = legacy.get("arrival")
    arrival_iso = None
    if isinstance(arrival, list) and len(arrival) == 3:
        arrived, left = _epoch_iso(arrival[0]), _epoch_iso(arrival[1])
        if arrived is not None and left is not None:
            arrival_iso = [arrived, left, bool(arrival[2])]
    is_home = legacy.get("is_home")
    return {
        "version": _LEGACY_STATE_VERSION,
        "episodes": lists["e"],
        "trips": lists["t"],
        "is_home": is_home if isinstance(is_home, bool) else None,
        "away_since": _epoch_iso(legacy.get("away_since")),
        "away_is_holiday": bool(legacy.get("away_is_holiday", False)),
        "arrival": arrival_iso,
    }


def sync_episode_columns(
    columns: dict[str, Any], snapshot: dict[str, Any], tz: tzinfo | None
) -> dict[str, Any]:
    """Write the v0.4 model's episode lists back into the permanent columns.

    The v0.4 model only ever (a) appends closed absences, (b) drops the newest
    one again on a home blip, (c) replaces its whole window from the recorder on
    a retrain, and (d) prunes a prefix by age. So the model's lists are the truth
    from their oldest departure on, and the stored episodes before it (pruned
    by the model, or older than its window) are kept. Stored episodes matching a
    model episode keep their day type and source; new ones get source ``l``.
    Excluded (``x``) episodes are always kept; a stored row departing at the
    snapshot's open absence (``away_since``) is dropped. A reset clears the columns
    in the coordinator. Returns normalised columns (sorted, capped). TODO(Task 9): remove.
    """
    try:
        old = EpisodeStore.from_columns(columns).to_columns()
    except ValueError:
        old = EpisodeStore().to_columns()
    fresh, _bad = _model_episodes(snapshot, tz, "l")
    # An absence in progress is never a closed episode: a row starting at it is the
    # fragment of a home blip saved before the blip departure. Drop it even when
    # the model holds no other episode (it would come back after a restart).
    open_start: int | None = None
    if snapshot.get("is_home") is False:
        try:
            away = _parse_iso(snapshot.get("away_since"))
        except ValueError:
            away = None
        open_start = int(away.timestamp()) if away is not None else None
    n = len(old["l"])
    orig = old.get("ok", "-" * n)
    rows = list(zip(old["l"], old["r"], old["k"], old["dt"], old["src"], orig, strict=True))
    rows = [row for row in rows if row[2] == "x" or row[0] != open_start]
    if not fresh and len(rows) == n:
        return old
    tol = int(MERGE_TOLERANCE.total_seconds())
    if fresh:
        cutoff = min(int(e.left_at.timestamp()) for e in fresh) - tol
    else:
        cutoff = max((row[0] for row in rows), default=0) + 1  # keep every stored row
    known = {(row[0], row[1], row[2]): (row[3], row[4]) for row in rows if row[2] != "x"}
    excluded = sorted(row[0] for row in rows if row[2] == "x")
    out = [row for row in rows if row[2] == "x" or row[0] < cutoff]
    for ep in fresh:
        left, ret = int(ep.left_at.timestamp()), int(ep.returned_at.timestamp())
        i = bisect_left(excluded, left - tol)
        if i < len(excluded) and excluded[i] <= left + tol:
            continue  # the user excluded this absence
        dt, src = known.get((left, ret, ep.kind), (ep.day_type, ep.source))
        out.append((left, ret, ep.kind, dt, src, "-"))
    cols: dict[str, Any] = {
        "v": old["v"],
        "l": [row[0] for row in out],
        "r": [row[1] for row in out],
        "k": "".join(row[2] for row in out),
        "dt": "".join(row[3] for row in out),
        "src": "".join(row[4] for row in out),
        "ok": "".join(row[5] for row in out),
    }
    return EpisodeStore.from_columns(cols).to_columns()

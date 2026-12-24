"""Input diagnostics as repair issues (spec §4.9, §4.11).

One issue per input problem, re-checked on every update and deleted as soon as the
problem is gone, when the person is no longer configured, or when the entry is
removed:

* ``no_gps_tracker``: a person without any tracker that reports coordinates (no
  tracker at all, or only router/Bluetooth ones). Homeward still works on habits
  alone (``gps: none`` in the reason), so the issue is a dismissible warning;
* ``home_zone_missing``: the configured home zone does not exist or has no
  coordinates (no distances, no GPS evidence).

A tracker that is unavailable or not reporting yet leaves the decision open: the
issue is neither created nor removed until it reports (no flapping at start-up).
Not fixable from the repairs dialog: the fix is in the person or zone settings
(``async_create_fix_flow`` only makes this a valid repairs platform).
* ``stored_person_unreadable``: the stored data of a person could not be read; it is
  kept aside in the store (``quarantine``) and the person starts over from the
  recorder history. Raised when that happens (a dismissible warning, kept across
  restarts until dismissed or the entry is removed).
"""

from __future__ import annotations

from collections.abc import Iterable

from homeassistant.components.repairs import ConfirmRepairFlow, RepairsFlow
from homeassistant.const import (
    ATTR_FRIENDLY_NAME,
    ATTR_LATITUDE,
    ATTR_LONGITUDE,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.core import HomeAssistant, State, callback
from homeassistant.helpers import issue_registry as ir

from .const import DOMAIN

ISSUE_NO_GPS_TRACKER = "no_gps_tracker"
ISSUE_HOME_ZONE_MISSING = "home_zone_missing"
ISSUE_STORED_PERSON_UNREADABLE = "stored_person_unreadable"


def _has_coordinates(state: State | None) -> bool:
    if state is None:
        return False
    attrs = state.attributes
    try:
        float(attrs[ATTR_LATITUDE])
        float(attrs[ATTR_LONGITUDE])
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _trackers(state: State) -> list[str]:
    trackers = [str(t) for t in state.attributes.get("device_trackers") or []]
    if (source := state.attributes.get("source")) and str(source) not in trackers:
        trackers.append(str(source))
    return trackers


def gps_tracker_status(hass: HomeAssistant, person_id: str) -> bool | None:
    """True: a tracker of the person (or the person itself) has coordinates. False:
    none can (no tracker, or every tracker reports without coordinates). None:
    undecided (the person or a tracker is missing, unknown or unavailable)."""
    person = hass.states.get(person_id)
    if person is None:
        return None
    if _has_coordinates(person):
        return True
    trackers = _trackers(person)
    if not trackers:
        return False  # nothing can ever report a position
    undecided = False
    for tracker in trackers:
        state = hass.states.get(tracker)
        if _has_coordinates(state):
            return True
        if state is None or state.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
            undecided = True
    return None if undecided else False


def _prefix(entry_id: str) -> str:
    return f"{entry_id}_"


def tracker_issue_id(entry_id: str, person_id: str) -> str:
    return f"{_prefix(entry_id)}{ISSUE_NO_GPS_TRACKER}_{person_id.split('.', 1)[-1]}"


def zone_issue_id(entry_id: str) -> str:
    return f"{_prefix(entry_id)}{ISSUE_HOME_ZONE_MISSING}"


def unreadable_issue_id(entry_id: str, person_id: str) -> str:
    return f"{_prefix(entry_id)}{ISSUE_STORED_PERSON_UNREADABLE}_{person_id.split('.', 1)[-1]}"


@callback
def async_raise_unreadable_person(hass: HomeAssistant, entry_id: str, person_id: str) -> None:
    """The stored data of ``person_id`` was unreadable and is kept aside."""
    state = hass.states.get(person_id)
    name = str(state.attributes.get(ATTR_FRIENDLY_NAME) or person_id) if state else person_id
    ir.async_create_issue(
        hass,
        DOMAIN,
        unreadable_issue_id(entry_id, person_id),
        is_fixable=False,
        is_persistent=True,
        severity=ir.IssueSeverity.WARNING,
        translation_key=ISSUE_STORED_PERSON_UNREADABLE,
        translation_placeholders={"person": name, "entity_id": person_id},
    )


class InputDiagnostics:
    """Keeps the input repair issues of one config entry in line with the inputs."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        self._hass = hass
        self._entry_id = entry_id
        self._created: set[str] = set()  # created by this run (no repeated creates)

    @callback
    def async_check(
        self, person_ids: Iterable[str], zone_id: str, zone_has_coordinates: bool
    ) -> None:
        """Create the issues of the current problems, delete the solved ones."""
        problems: dict[str, tuple[str, dict[str, str]]] = {}
        keep: set[str] = set()  # undecided: left as they are
        for person_id in person_ids:
            issue_id = tracker_issue_id(self._entry_id, person_id)
            status = gps_tracker_status(self._hass, person_id)
            if status is None:
                keep.add(issue_id)
            elif status is False:
                state = self._hass.states.get(person_id)
                name = (
                    str(state.attributes.get(ATTR_FRIENDLY_NAME) or person_id)
                    if state
                    else person_id
                )
                problems[issue_id] = (
                    ISSUE_NO_GPS_TRACKER,
                    {"person": name, "entity_id": person_id},
                )
        if not zone_has_coordinates:
            problems[zone_issue_id(self._entry_id)] = (ISSUE_HOME_ZONE_MISSING, {"zone": zone_id})
        for issue_id, (key, placeholders) in problems.items():
            if issue_id in self._created:
                continue
            ir.async_create_issue(
                self._hass,
                DOMAIN,
                issue_id,
                is_fixable=False,
                is_persistent=True,  # kept across a restart until checked again
                severity=ir.IssueSeverity.WARNING,
                translation_key=key,
                translation_placeholders=placeholders,
            )
            self._created.add(issue_id)
        for issue_id in entry_issue_ids(self._hass, self._entry_id):
            if issue_id not in problems and issue_id not in keep:
                ir.async_delete_issue(self._hass, DOMAIN, issue_id)
                self._created.discard(issue_id)


async def async_create_fix_flow(
    hass: HomeAssistant, issue_id: str, data: dict[str, str | int | float | None] | None
) -> RepairsFlow:
    """The issues are not fixable; a confirmation flow keeps the platform valid."""
    return ConfirmRepairFlow()


def entry_issue_ids(hass: HomeAssistant, entry_id: str) -> list[str]:
    """The issues this module raises for the config entry (its two kinds only)."""
    trackers = tracker_issue_id(entry_id, "person.")
    zone = zone_issue_id(entry_id)
    return [
        issue_id
        for (domain, issue_id) in ir.async_get(hass).issues
        if domain == DOMAIN and (issue_id.startswith(trackers) or issue_id == zone)
    ]


@callback
def async_delete_entry_issues(hass: HomeAssistant, entry_id: str) -> None:
    """The entry is removed: so are its issues (the unreadable-person ones too)."""
    unreadable = unreadable_issue_id(entry_id, "person.")
    for issue_id in entry_issue_ids(hass, entry_id):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
    for domain, issue_id in list(ir.async_get(hass).issues):
        if domain == DOMAIN and issue_id.startswith(unreadable):
            ir.async_delete_issue(hass, DOMAIN, issue_id)

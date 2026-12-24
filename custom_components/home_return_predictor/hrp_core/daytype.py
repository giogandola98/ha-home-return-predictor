"""Local date -> day type (``w`` work / ``r`` rest). Standard library only.

A departure day is rest on a local Saturday or Sunday, or when the day-type
sources say so (``is_rest_day``, spec §4.5): any ``calendar.*`` with an event now,
or any ``workday``-style ``binary_sensor.*`` that is off. The flag is taken at the
departure and stamped on the episode when it closes.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, tzinfo

from .types import DayType


def day_type(left_at: datetime, tz: tzinfo | None, is_holiday: bool = False) -> DayType:
    """``r`` (rest) on a local Saturday/Sunday or a holiday, else ``w`` (work)."""
    local = left_at.astimezone(tz) if tz is not None else left_at
    return "r" if is_holiday or local.weekday() >= 5 else "w"


def is_rest_day(events: Iterable[bool], workdays: Iterable[bool | None]) -> bool:
    """The rest flag of the day-type sources, OR-ed (spec §4.5).

    ``events``: per calendar, whether an event is on. ``workdays``: per
    ``workday``-style sensor, whether it says "work" (already inverted for an
    inverted sensor; None when unknown, which says nothing). A source can only add
    rest days: a weekend stays rest whatever a sensor says.
    """
    return any(events) or any(w is False for w in workdays)


# Day weights of the day-aware experts (spec §4.4).
SAME_WEEKDAY_WEIGHT = 1.0
SAME_DAY_TYPE_WEIGHT = 0.5
OTHER_DAY_WEIGHT = 0.15


def day_weight(weekday: int, kind: DayType, ref_weekday: int, ref_kind: DayType) -> float:
    """Similarity of a past departure day to the reference day.

    Same weekday and day type 1.0, same day type 0.5, other 0.15. A rest day that
    falls on the reference weekday (a holiday Monday) counts as another day type:
    it behaves like a Sunday, not like that weekday.
    """
    if kind != ref_kind:
        return OTHER_DAY_WEIGHT
    return SAME_WEEKDAY_WEIGHT if weekday == ref_weekday else SAME_DAY_TYPE_WEIGHT

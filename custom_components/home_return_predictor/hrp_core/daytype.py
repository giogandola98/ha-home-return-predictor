"""Local date -> day type (``w`` work / ``r`` rest). Standard library only.

For now: weekday plus the holiday flag (the configured holiday calendar). The
day-type sources of Phase 5 extend this.
"""

from __future__ import annotations

from datetime import datetime, tzinfo

from .types import DayType


def day_type(left_at: datetime, tz: tzinfo | None, is_holiday: bool = False) -> DayType:
    """``r`` (rest) on a local Saturday/Sunday or a holiday, else ``w`` (work)."""
    local = left_at.astimezone(tz) if tz is not None else left_at
    return "r" if is_holiday or local.weekday() >= 5 else "w"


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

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

"""Evidence clock: age measured in observed days, not calendar days."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from hrp_core.base import AbsenceEpisode
from hrp_core.clock import EvidenceClock, observed_days

UTC = UTC
ROME = ZoneInfo("Europe/Rome")


def ep(left: datetime, hours: float = 2.0) -> AbsenceEpisode:
    return AbsenceEpisode(left, left + timedelta(hours=hours), left.astimezone(UTC).weekday())


def daily(start: datetime, n: int) -> list[AbsenceEpisode]:
    return [ep(start + timedelta(days=i)) for i in range(n)]


def test_gap_does_not_age_evidence() -> None:
    start = datetime(2025, 3, 3, 9, 0, tzinfo=UTC)
    eps = daily(start, 30) + daily(start + timedelta(days=44), 5)
    clock = EvidenceClock(eps, UTC)
    assert clock.age_days(29) == 5
    assert clock.age_days(34) == 0
    assert clock.age_days(0) == 34


def test_same_local_day_shares_index() -> None:
    d = datetime(2025, 3, 3, 8, 0, tzinfo=UTC)
    eps = [ep(d), ep(d + timedelta(hours=6)), ep(d + timedelta(days=1)), ep(d + timedelta(days=2))]
    clock = EvidenceClock(eps, UTC)
    assert clock.age_days(0) == clock.age_days(1) == 2
    assert clock.age_days(2) == 1
    assert len(observed_days(eps, UTC)) == 3


def test_trip_day_not_observed() -> None:
    start = datetime(2025, 3, 3, 9, 0, tzinfo=UTC)
    trip = ep(start + timedelta(days=2), hours=100)
    eps = [ep(start), ep(start + timedelta(days=1)), trip, ep(start + timedelta(days=7))]
    days = observed_days(eps, UTC, trips=[trip])
    assert [d.day for d in days] == [3, 4, 10]
    clock = EvidenceClock(eps, UTC, trips=[trip])
    assert clock.age_days(0) == 2
    assert clock.age_days(3) == 0
    assert clock.age_days(2) == 1  # trip sits on a day with no observed days of its own


def test_dst_change_day_local_date() -> None:
    # 2025-03-30 is the CET -> CEST switch; 00:30 local = 23:30 UTC on the 29th.
    left = datetime(2025, 3, 30, 0, 30, tzinfo=ROME)
    assert left.astimezone(UTC).day == 29
    assert observed_days([ep(left)], ROME)[0].isoformat() == "2025-03-30"
    # 2025-10-26 switch back; 00:30 local is still the 26th.
    left2 = datetime(2025, 10, 26, 0, 30, tzinfo=ROME)
    assert observed_days([ep(left2)], ROME)[0].isoformat() == "2025-10-26"


def test_tz_changes_only_local_assignment() -> None:
    left = datetime(2025, 3, 3, 23, 30, tzinfo=UTC)
    nxt = left + timedelta(days=1, hours=-10)  # 13:30 UTC on the 4th
    eps = [ep(left), ep(nxt)]
    assert [d.day for d in observed_days(eps, UTC)] == [3, 4]
    assert [d.day for d in observed_days(eps, ROME)] == [4]
    assert EvidenceClock(eps, UTC).age_days(0) == 1
    assert EvidenceClock(eps, ROME).age_days(0) == 0

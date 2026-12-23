"""Shape tests of the synthetic generators (iPhone GPS, trips, couples, zones)."""

from __future__ import annotations

from datetime import date, timedelta

from hrp_core.house_metric import empty_periods
from hrp_core.synthetic import (
    _local,
    couple,
    fixed_schedule_person,
    iphone_fixes,
    trip,
    workplace_zone,
    zone_passby,
)


def _minutes(a, b) -> float:
    return (b - a).total_seconds() / 60.0


def test_iphone_fixes_are_sparse_on_the_move_and_silent_when_stopped() -> None:
    base = fixed_schedule_person(days=30, seed=3)
    tl = iphone_fixes(base)
    assert [a.left_at for a in tl.absences] == [a.left_at for a in base.absences]
    assert tl.style == "iphone" and len(tl.fixes) < len(base.fixes) / 2
    gaps = [_minutes(a.ts, b.ts) for a, b in zip(tl.fixes, tl.fixes[1:], strict=False)]
    bursts = sum(1 for g in gaps if g < 1.0)
    moving = [g for g in gaps if 1.0 <= g <= 10.0]
    assert bursts > 0  # bursts of fixes within a minute
    assert moving and 3.0 <= sorted(moving)[len(moving) // 2] <= 6.5  # ~5 min apart
    # a work day: a single fix while parked at the office (the long silent stretch)
    work = next(a for a in tl.absences if a.kind == "work")
    mid = tl.fixes_between(work.left_at + timedelta(hours=3), work.returned_at - timedelta(hours=3))
    assert len(mid) == 0


def test_trip_replaces_the_overlapping_absences() -> None:
    base = fixed_schedule_person(days=30, seed=3)
    start = _local(base.absences[10].left_at.date(), 9 * 60, base.tz)
    tl = trip(base, start, seed=5)
    trips = [a for a in tl.absences if a.kind == "trip"]
    assert len(trips) == 1
    t = trips[0]
    assert 2 * 1440 <= _minutes(t.left_at, t.returned_at) <= 5 * 1440
    assert 100 <= t.destination_km <= 600
    assert not any(
        a.left_at < t.returned_at and a.returned_at > t.left_at for a in tl.absences if a is not t
    )
    far = tl.fixes_between(t.left_at + timedelta(hours=12), t.returned_at - timedelta(hours=12))
    assert far and min(f.distance_m for f in far) > 50_000


def test_couple_returns_together_with_colocated_fixes() -> None:
    a, b = couple(days=60, seed=4, together_share=0.5)
    joint = [x for x in a.absences if x.kind == "together"]
    assert joint and {(x.left_at, x.returned_at) for x in joint} <= {
        (y.left_at, y.returned_at) for y in b.absences
    }
    # co-located: during a joint outing both phones report similar distances
    ab = next(x for x in joint if _minutes(x.left_at, x.returned_at) > 60)
    fa = a.fixes_between(ab.left_at, ab.returned_at)
    fb = b.fixes_between(ab.left_at, ab.returned_at)
    assert fa and fb
    for f in fa:
        if f.accuracy_m > 60:
            continue
        near = min(fb, key=lambda g: abs(_minutes(f.ts, g.ts)))
        if abs(_minutes(f.ts, near.ts)) < 1 and near.accuracy_m <= 60:
            assert abs(f.distance_m - near.distance_m) < 1500
    # a sizeable share of the empty-house periods ends with both arriving together
    presence = {
        "a": [(t.ts, t.is_home) for t in a.transitions],
        "b": [(t.ts, t.is_home) for t in b.transitions],
    }
    periods = empty_periods(presence, step_minutes=5)
    together = sum(1 for p in periods if len(p.arrivals) == 2)
    assert 0.15 <= together / len(periods) <= 0.6
    # without shared outings nobody arrives together
    a0, b0 = couple(days=60, seed=4, together_share=0.0)
    assert not [x for x in a0.absences if x.kind == "together"]


def test_zone_passby_never_returns_home() -> None:
    tl = zone_passby(days=60, seed=6, rate=0.5, style="android")  # dense: the closest fix
    assert len(zone_passby(days=60, seed=6, rate=0.5).fixes) < len(tl.fixes)
    by_home = [a for a in tl.absences if a.drive_by_at is not None]
    assert by_home
    for ab in by_home:
        near = tl.fixes_between(ab.drive_by_at - timedelta(minutes=10), ab.drive_by_at)
        assert near and 150 <= min(f.distance_m for f in near) <= 1500
        assert ab.returned_at - ab.drive_by_at > timedelta(hours=1)
    passes = [e for e in tl.zone_events if e.entered]
    assert passes and all(e.zone == "work" for e in passes)
    for e in passes:  # a pass through the work zone happens in the middle of an absence
        ab = next(a for a in tl.absences if a.left_at <= e.ts <= a.returned_at)
        assert ab.returned_at - e.ts > timedelta(minutes=20)


def test_workplace_zone_exit_to_home_time_is_stable() -> None:
    tl = workplace_zone(days=40, seed=7, travel_minutes=20)
    exits = [e for e in tl.zone_events if not e.entered]
    enters = [e for e in tl.zone_events if e.entered]
    assert len(exits) == len(enters) == len(tl.absences) > 20
    for ab, ex in zip(tl.absences, exits, strict=True):
        assert ab.left_at < ex.ts < ab.returned_at
        assert 18.5 <= _minutes(ex.ts, ab.returned_at) <= 21.5


# --- scenario catalogue (Task 3) ---------------------------------------------------------

EXPECTED_SCENARIOS = {
    "office",
    "rotating_shift",
    "irregular",
    "sparse",
    "retiree",
    "couple",
    "holiday_14d",
    "two_short_trips",
    "ill_at_home_14d",
    "tracker_outage_14d",
    "departure_shift",
    "return_shift",
    "no_gps",
    "ios_sparse_gps",
    "android_dense_gps",
    "daily_drive_by",
    "holiday_driving_far",
    "dst_change",
    "across_midnight",
    "unpredictable",
}


def test_unpredictable_person_has_no_schedule_and_no_gps() -> None:
    import statistics

    from hrp_core.synthetic import SCENARIOS

    tl = SCENARIOS["unpredictable"](1)
    assert not tl.fixes and not tl.zone_events
    hours = [a.left_at.astimezone(tl.tz).hour for a in tl.absences]
    assert min(hours) <= 1 and max(hours) >= 22  # departures over the whole day
    # memoryless: 20 min + Exponential(mean 3 h), resampled above 30 h (no hard cap)
    extra = [_minutes(a.left_at, a.returned_at) - 20 for a in tl.absences]
    assert min(extra) >= 0 and max(extra) <= 30 * 60 - 20
    assert 150 <= statistics.fmean(extra) <= 210
    assert max(extra) > 10 * 60  # the tail goes past the old 10 h cap
    long = [x for x in extra if x > 180]
    assert 150 <= statistics.fmean(long) - 180 <= 210  # E[X - t | X > t] = E[X]


def _long(tl, hours):
    return [a for a in tl.absences if _minutes(a.left_at, a.returned_at) > hours * 60]


def _max_silent_days(tl) -> float:
    ts = [t.ts for t in tl.transitions]
    return max((_minutes(a, b) / 1440 for a, b in zip(ts, ts[1:], strict=False)), default=0.0)


def test_scenarios_catalogue_is_complete_and_deterministic() -> None:
    from hrp_core.synthetic import SCENARIOS

    assert set(SCENARIOS) == EXPECTED_SCENARIOS
    for name, build in SCENARIOS.items():
        tl = build(5)
        assert tl.absences and tl.transitions, name
        again = build(5)
        assert again.absences == tl.absences and again.transitions == tl.transitions, name
        assert again.fixes == tl.fixes, name
        other = build(6)
        assert other.absences != tl.absences, name


def test_holiday_has_exactly_one_absence_over_13_days() -> None:
    from hrp_core.synthetic import SCENARIOS

    for name in ("holiday_14d", "holiday_driving_far"):
        tl = SCENARIOS[name](3)
        assert len(_long(tl, 13 * 24)) == 1, name
    far = SCENARIOS["holiday_driving_far"](3)
    hol = _long(far, 13 * 24)[0]
    mid = far.fixes_between(hol.left_at + timedelta(days=2), hol.returned_at - timedelta(days=2))
    assert mid and min(f.distance_m for f in mid) > 900_000


def test_two_short_trips_and_no_long_absence() -> None:
    from hrp_core.synthetic import SCENARIOS

    tl = SCENARIOS["two_short_trips"](3)
    trips = [a for a in tl.absences if a.kind == "trip"]
    assert len(trips) == 2 and not _long(tl, 6 * 24)


def test_couple_scenario_joint_return_share_and_pair_helper() -> None:
    from hrp_core.synthetic import SCENARIOS, couple_scenario_pair

    a, b = couple_scenario_pair(8)
    assert SCENARIOS["couple"](8).absences == a.absences
    share = sum(1 for x in a.absences if x.kind == "together") / len(a.absences)
    joint = {(x.left_at, x.returned_at) for x in b.absences if x.kind == "together"}
    assert {(x.left_at, x.returned_at) for x in a.absences if x.kind == "together"} == joint
    periods = empty_periods(
        {
            "a": [(t.ts, t.is_home) for t in a.transitions],
            "b": [(t.ts, t.is_home) for t in b.transitions],
        },
        step_minutes=5,
    )
    assert 0.4 <= sum(1 for p in periods if len(p.arrivals) == 2) / len(periods) <= 0.6, share


def test_outage_and_ill_have_a_14_day_silent_stretch_at_home() -> None:
    from hrp_core.synthetic import SCENARIOS

    for name in ("tracker_outage_14d", "ill_at_home_14d"):
        tl = SCENARIOS[name](2)
        assert _max_silent_days(tl) >= 14, name
        assert tl.transitions[-1].is_home, name  # recorded home
    out = SCENARIOS["tracker_outage_14d"](2)
    ts = [t.ts for t in out.transitions]
    gap = max(zip(ts, ts[1:], strict=False), key=lambda p: p[1] - p[0])
    assert not out.fixes_between(gap[0] + timedelta(seconds=1), gap[1] - timedelta(seconds=1))
    ill = SCENARIOS["ill_at_home_14d"](2)
    ts = [t.ts for t in ill.transitions]
    gap = max(zip(ts, ts[1:], strict=False), key=lambda p: p[1] - p[0])
    assert not [a for a in ill.absences if gap[0] < a.left_at < gap[1]]


def test_gps_scenarios_and_shifts() -> None:
    from hrp_core.synthetic import SCENARIOS

    assert SCENARIOS["no_gps"](1).fixes == []
    assert SCENARIOS["ios_sparse_gps"](1).style == "iphone"
    assert SCENARIOS["android_dense_gps"](1).style == "android"
    assert len(SCENARIOS["ios_sparse_gps"](1).fixes) < len(SCENARIOS["android_dense_gps"](1).fixes)
    assert sum(1 for a in SCENARIOS["daily_drive_by"](1).absences if a.drive_by_at) > 40

    def mean_leave(tl, lo, hi):
        w = [a for a in tl.absences if a.kind == "work"][lo:hi]
        return sum(
            (a.left_at.astimezone(tl.tz).hour * 60 + a.left_at.astimezone(tl.tz).minute) for a in w
        ) / len(w)

    dep = SCENARIOS["departure_shift"](1)
    assert mean_leave(dep, -20, None) - mean_leave(dep, 0, 20) > 150
    ret = SCENARIOS["return_shift"](1)
    assert abs(mean_leave(ret, -20, None) - mean_leave(ret, 0, 20)) < 30

    def mean_return(tl, lo, hi):
        w = [a for a in tl.absences if a.kind == "work"][lo:hi]
        return sum(
            (a.returned_at.astimezone(tl.tz).hour * 60 + a.returned_at.astimezone(tl.tz).minute)
            for a in w
        ) / len(w)

    assert abs(mean_return(ret, -20, None) - mean_return(ret, 0, 20) - 150) < 20


def test_dst_and_midnight_scenarios() -> None:
    from hrp_core.synthetic import SCENARIOS

    dst = SCENARIOS["dst_change"](1)
    # the night out leaves on Sat 2026-03-28 and returns on Sun 2026-03-29, across the
    # 02:00 -> 03:00 switch (Europe/Rome)
    night_out = [
        a
        for a in dst.absences
        if a.left_at.astimezone(dst.tz).date() == date(2026, 3, 28)
        and a.returned_at.astimezone(dst.tz).date() == date(2026, 3, 29)
    ]
    assert len(night_out) == 1
    assert night_out[0].left_at.astimezone(dst.tz).utcoffset() == timedelta(hours=1)
    assert night_out[0].returned_at.astimezone(dst.tz).utcoffset() == timedelta(hours=2)
    # and the autumn switch: the night out of Sat 24 -> Sun 25 October (03:00 -> 02:00)
    autumn = [
        a
        for a in dst.absences
        if a.left_at.astimezone(dst.tz).date() == date(2026, 10, 24)
        and a.returned_at.astimezone(dst.tz).date() == date(2026, 10, 25)
    ]
    assert len(autumn) == 1
    assert autumn[0].left_at.astimezone(dst.tz).utcoffset() == timedelta(hours=2)
    assert autumn[0].returned_at.astimezone(dst.tz).utcoffset() == timedelta(hours=1)
    # local 22:00 -> 05:00 lasts 8 real hours across the 25-hour day
    assert autumn[0].returned_at - autumn[0].left_at == timedelta(hours=8)
    mid = SCENARIOS["across_midnight"](1)
    crossing = [
        a
        for a in mid.absences
        if a.left_at.astimezone(mid.tz).date() != a.returned_at.astimezone(mid.tz).date()
    ]
    assert len(crossing) > 60

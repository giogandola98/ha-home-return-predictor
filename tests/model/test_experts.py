"""Experts (spec §4.4): weighted residual durations per view and variant. Synthetic data."""

from __future__ import annotations

import math
import random
import time
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from hrp_core.clock import EvidenceClock
from hrp_core.daytype import day_weight
from hrp_core.experts import EXPERTS, Expert, Situation, prepare, residuals
from hrp_core.types import Episode

ROME = ZoneInfo("Europe/Rome")
MONDAY = date(2026, 3, 2)


def _at(day: date, hh: int, mm: int = 0, tz=UTC) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=tz)


def _ep(left: datetime, minutes: float, kind: str = "e", tz=UTC) -> Episode:
    dt = "r" if left.astimezone(tz).weekday() >= 5 else "w"
    return Episode(left, left + timedelta(minutes=minutes), kind, dt, "l")  # type: ignore[arg-type]


def _workdays(n: int, start: date = MONDAY) -> list[date]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _office(days: list[date], tz=UTC) -> list[Episode]:
    """08:00 -> 17:30 (570 min) on each day."""
    return [_ep(_at(d, 8, tz=tz), 570, tz=tz) for d in days]


def _expert(view: str, aware: bool = False, short: bool = False) -> Expert:
    (e,) = [
        x
        for x in EXPERTS
        if x.view == view
        and (view == "duration" or (x.day_aware, x.short_memory) == (aware, short))
    ]
    return e


def _views(view: str) -> list[Expert]:
    return [e for e in EXPERTS if e.view == view]


def test_nine_experts_cover_every_variant() -> None:
    assert len(EXPERTS) == 9
    assert len({e.name for e in EXPERTS}) == 9
    for view in ("departure", "clock"):
        assert {(e.day_aware, e.short_memory) for e in _views(view)} == {
            (True, True),
            (True, False),
            (False, True),
            (False, False),
        }
    (duration,) = _views("duration")
    assert not duration.day_aware and not duration.short_memory


def test_departure_view_identical_office_days_give_330() -> None:
    days = _workdays(11)
    history = prepare(_office(days[:-1]), None, UTC)
    today = days[-1]
    s = Situation(_at(today, 8), _at(today, 12), "w")
    for expert in _views("departure") + _views("duration"):
        pairs = residuals(expert, history, s)
        assert len(pairs) == 10, expert.name
        assert all(r == pytest.approx(330.0) for r, _ in pairs), expert.name
        assert all(w > 0 for _, w in pairs)


def test_clock_view_late_departure_gives_330_and_departure_view_down_weights_it() -> None:
    days = _workdays(11)
    history = prepare(_office(days[:-1]), None, UTC)
    today = days[-1]
    late = Situation(_at(today, 10, 30), _at(today, 12), "w")
    for expert in _views("clock"):
        pairs = residuals(expert, history, late)
        assert len(pairs) == 10, expert.name
        assert all(r == pytest.approx(330.0) for r, _ in pairs), expert.name
    on_time = Situation(_at(today, 8), _at(today, 12), "w")
    for expert in _views("departure"):
        w_late = sum(w for _, w in residuals(expert, history, late))
        w_on_time = sum(w for _, w in residuals(expert, history, on_time))
        assert w_late < 0.15 * w_on_time, expert.name


def test_trip_longer_than_elapsed_appears_in_every_view() -> None:
    days = _workdays(10)
    saturday = MONDAY + timedelta(days=5)
    trip = _ep(_at(saturday, 9), 3 * 1440, kind="t")
    history = prepare([*_office(days), trip], None, UTC)
    today = days[-1] + timedelta(days=3)  # the Monday after the trip
    s = Situation(_at(today, 8), _at(today, 20), "w")  # 720 min away: no office day left
    for expert in EXPERTS:
        pairs = residuals(expert, history, s)
        assert pairs, expert.name
        if expert.view == "clock":
            # o = 20:00 - 09:00 = 660 (and 2100): both still inside the 3-day trip
            assert {round(r) for r, _ in pairs} == {3 * 1440 - 660, 3 * 1440 - 2100}
        else:
            assert [round(r) for r, _ in pairs] == [3 * 1440 - 720], expert.name


def test_excluded_and_not_yet_closed_episodes_are_ignored() -> None:
    days = _workdays(4)
    eps = _office(days[:2])
    excluded = _ep(_at(days[2], 8), 570, kind="x")
    future = _ep(_at(days[3], 8), 570)  # returns after `now`
    history = prepare([*eps, excluded, future], None, UTC)
    s = Situation(_at(days[3], 8), _at(days[3], 12), "w")
    for expert in EXPERTS:
        assert len(residuals(expert, history, s)) == 2, expert.name


def test_no_residual_is_ever_non_positive() -> None:
    rng = random.Random(7)
    eps = []
    day = MONDAY
    for _ in range(120):
        for _ in range(rng.randint(0, 3)):
            left = _at(day, rng.randint(0, 23), rng.randint(0, 59))
            eps.append(_ep(left, rng.choice([30, 60, 90, 240, 570, 600, 2000, 4000])))
        day += timedelta(days=1)
    history = prepare(eps, None, UTC)
    left = _at(day + timedelta(days=5), 7)
    for d in (0, 30, 60, 90, 240, 570, 600, 1440, 2000, 3999, 4000, 6000):
        s = Situation(left, left + timedelta(minutes=d), "w")
        for expert in EXPERTS:
            for r, w in residuals(expert, history, s):
                assert r > 0, (expert.name, d)
                assert w > 0 and math.isfinite(w), (expert.name, d)


def test_short_memory_halves_weight_at_30_observed_days() -> None:
    days = [MONDAY + timedelta(days=i) for i in range(31)]
    # a 10-day gap without any absence must not age the evidence
    days = days[:10] + [d + timedelta(days=10) for d in days[10:]]
    eps = _office(days)
    history = prepare(eps, None, UTC)
    today = days[-1]
    # Departure view: a second absence today, after today's office day has closed.
    s = Situation(_at(today, 18), _at(today, 18, 30), "w")
    # Clock view: an episode still running at "now" cannot have closed today, so the
    # situation is the next day; the newest episode is 1 observed day old, the oldest 31.
    nxt = today + timedelta(days=1)
    s_clock = Situation(_at(nxt, 8), _at(nxt, 12), "w")
    for view, sit in (("departure", s), ("clock", s_clock)):
        short = residuals(_expert(view, aware=False, short=True), history, sit)
        long = residuals(_expert(view, aware=False, short=False), history, sit)
        assert len(short) == len(long) == 31
        oldest, newest = short[0][1], short[-1][1]
        assert oldest / newest == pytest.approx(0.5), view
        assert long[0][1] == pytest.approx(long[-1][1]), view
    assert residuals(_expert("departure", short=True), history, s)[-1][1] == pytest.approx(
        residuals(_expert("departure", short=False), history, s)[-1][1]
    )  # today's episode: age 0, full weight


def test_short_memory_counts_the_current_day_as_observed() -> None:
    """Yesterday's episode is one observed day old once a new day's absence started."""
    days = [MONDAY, MONDAY + timedelta(days=1)]
    history = prepare(_office(days), None, UTC)
    today = MONDAY + timedelta(days=2)
    s = Situation(_at(today, 8), _at(today, 9), "w")
    (old, yesterday) = residuals(_expert("departure", short=True), history, s)
    assert old[1] == pytest.approx(0.5 ** (2 / 30))
    assert yesterday[1] == pytest.approx(0.5 ** (1 / 30))


def test_explicit_clock_defines_the_observed_days() -> None:
    days = [MONDAY, MONDAY + timedelta(days=1)]
    eps = _office(days)
    extra = [_ep(_at(MONDAY + timedelta(days=d), 8), 60) for d in range(5, 35)]
    clock = EvidenceClock([*eps, *extra], UTC)  # 30 more observed days not in history
    history = prepare(eps, clock, UTC)
    today = MONDAY + timedelta(days=34)
    s = Situation(_at(today, 8), _at(today, 9), "w")
    (first, second) = residuals(_expert("departure", short=True), history, s)
    assert first[1] == pytest.approx(0.5 ** (31 / 30))
    assert second[1] == pytest.approx(0.5 ** (30 / 30))


def test_day_blind_weights_saturday_and_tuesday_equally() -> None:
    tuesday = MONDAY + timedelta(days=1)
    thursday = MONDAY + timedelta(days=3)
    saturday = MONDAY + timedelta(days=5)
    eps = [_ep(_at(d, 8), 570) for d in (tuesday, thursday, saturday)]
    history = prepare(eps, None, UTC)
    next_tuesday = tuesday + timedelta(days=7)
    s = Situation(_at(next_tuesday, 8), _at(next_tuesday, 12), "w")
    for view in ("departure", "clock"):
        blind = [w for _, w in residuals(_expert(view, aware=False), history, s)]
        assert blind[0] == pytest.approx(blind[2]), view  # Tuesday == Saturday
        assert blind[0] == pytest.approx(blind[1]), view
        aware = [w for _, w in residuals(_expert(view, aware=True), history, s)]
        assert aware[1] / aware[0] == pytest.approx(0.5), view  # same day type
        assert aware[2] / aware[0] == pytest.approx(0.15), view  # other day type


def test_day_weight_values() -> None:
    assert day_weight(1, "w", 1, "w") == 1.0
    assert day_weight(3, "w", 1, "w") == 0.5
    assert day_weight(5, "r", 1, "w") == 0.15
    # a holiday on the same weekday behaves like a rest day, not like that weekday
    assert day_weight(1, "r", 1, "w") == 0.15


def test_departure_time_of_day_is_local_across_dst() -> None:
    winter = date(2026, 3, 23)  # Monday before the DST change (29 March)
    summer = date(2026, 3, 30)
    eps = _office([winter, summer], tz=ROME)
    history = prepare(eps, None, ROME)
    day = date(2026, 3, 31)
    s = Situation(_at(day, 8, tz=ROME), _at(day, 12, tz=ROME), "w")
    pairs = residuals(_expert("departure", aware=False), history, s)
    assert [round(r) for r, _ in pairs] == [330, 330]
    assert pairs[0][1] == pytest.approx(pairs[1][1])  # both depart at 08:00 local


def test_situation_validation() -> None:
    t = datetime(2026, 3, 2, 8, tzinfo=UTC)
    with pytest.raises(ValueError):
        Situation(t, t - timedelta(minutes=1), "w")
    with pytest.raises(ValueError):
        Situation(datetime(2026, 3, 2, 8), datetime(2026, 3, 2, 9), "w")
    with pytest.raises(ValueError):
        Situation(t, t, "x")  # type: ignore[arg-type]


def test_budget_nine_experts_at_2000_episodes() -> None:
    rng = random.Random(3)
    eps, day = [], MONDAY
    while len(eps) < 2000:
        for _ in range(3):
            left = _at(day, rng.randint(6, 20), rng.randint(0, 59))
            eps.append(_ep(left, rng.choice([45, 120, 300, 570])))
        day += timedelta(days=1)
    history = prepare(eps, None, UTC)
    left = _at(day + timedelta(days=1), 8)
    t = time.perf_counter()
    for step in range(10):  # ten landmarks of one absence
        s = Situation(left, left + timedelta(minutes=15 * step), "w")
        for expert in EXPERTS:
            residuals(expert, history, s)
    per_prediction = (time.perf_counter() - t) / 10
    assert per_prediction < 0.05  # spec §4.4 budget is 50 ms on a Pi 4 incl. the CDF


def test_departure_kernel_is_circular_over_midnight() -> None:
    late = _ep(_at(MONDAY, 23, 30), 600)
    history = prepare([late], None, UTC)
    day = MONDAY + timedelta(days=2)
    s = Situation(_at(day, 0, 15), _at(day, 1), "w")  # 45 min after 23:30, over midnight
    ((_, w),) = residuals(_expert("departure", aware=False), history, s)
    assert w == pytest.approx(math.exp(-0.5 * (45 / 75) ** 2))


def test_elapsed_minutes_are_real_minutes_across_the_dst_night() -> None:
    """Fix round 1: local-aware inputs sharing one tzinfo must not give wall-clock time."""
    night = date(2026, 3, 29)  # spring forward in Rome: 02:00 -> 03:00
    s = Situation(_at(night, 1, tz=ROME), _at(night, 9, tz=ROME), "r")
    assert s.elapsed_minutes == 420
    assert s.left_at.tzinfo is UTC and s.now.tzinfo is UTC
    past = _ep(_at(date(2026, 3, 22), 1, tz=ROME), 600, tz=ROME)  # 01:00 -> 11:00
    history = prepare([past], None, ROME)
    for expert in _views("departure") + _views("duration"):
        assert [round(r) for r, _ in residuals(expert, history, s)] == [180], expert.name


def test_clock_view_dst_behaviour_is_pinned() -> None:
    """The clock view works on wall-clock offsets (documented in the module):
    the current absence is right across DST, a past DST-crossing episode is off by
    the shift."""
    # current absence across spring forward; past 01:00 -> 10:00 local (540 min)
    past = _ep(_at(date(2026, 3, 22), 1, tz=ROME), 540, tz=ROME)
    night = date(2026, 3, 29)
    s = Situation(_at(night, 1, tz=ROME), _at(night, 9, tz=ROME), "r")
    clock = _expert("clock", aware=False)
    ((r, _),) = residuals(clock, prepare([past], None, ROME), s)
    assert round(r) == 60  # back at 10:00 local, as that episode was
    # past episode across spring forward: 01:00 -> 10:00 local is 480 real minutes
    crossing = Episode(_at(night, 1, tz=ROME), _at(night, 10, tz=ROME), "e", "r", "l")
    history = prepare([crossing], None, ROME)
    week = date(2026, 4, 5)
    at_8 = Situation(_at(week, 1, tz=ROME), _at(week, 8, tz=ROME), "r")
    ((r, _),) = residuals(clock, history, at_8)
    assert round(r) == 60  # wall clock says 120 (it returned at 10:00): off by the shift
    at_9 = Situation(_at(week, 1, tz=ROME), _at(week, 9, tz=ROME), "r")
    assert residuals(clock, history, at_9) == []  # "already over" although it ran to 10:00


def test_short_memory_half_life_is_configurable() -> None:
    """The short-memory half-life (observed days, spec §4.10 Advanced) shapes the
    short-memory weights only; 30 observed days is the default."""
    days = _workdays(41)
    eps = _office(days[:-1])
    s = Situation(_at(days[-1], 8), _at(days[-1], 9), "w")
    default = prepare(eps, None, UTC)
    same = prepare(eps, None, UTC, short_memory_half_life_days=30.0)
    quick = prepare(eps, None, UTC, short_memory_half_life_days=5.0)
    assert default.absence_weights(s)[2] == same.absence_weights(s)[2]
    mem_default, mem_quick = default.absence_weights(s)[2], quick.absence_weights(s)[2]
    # the latest absence is one observed day back, the first one 40
    assert mem_default[-1] == pytest.approx(0.5 ** (1 / 30))
    assert mem_quick[-1] == pytest.approx(0.5 ** (1 / 5))
    assert mem_quick[0] == pytest.approx(0.5 ** (40 / 5))
    # the long-memory and departure weights do not move
    assert default.absence_weights(s)[:2] == quick.absence_weights(s)[:2]

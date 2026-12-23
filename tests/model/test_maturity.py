"""Episode-based maturity (spec section 4.7): conservative alarm precision, absence window."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from hrp_core.maturity import MaturityReport, beta_quantile, maturity
from hrp_core.scoring import ScoreRecord, encode_served, landmarks
from hrp_core.types import Episode

T0 = datetime(2026, 3, 2, 8, 0, tzinfo=UTC)
HORIZON = 90.0
THRESHOLD = 0.6
AUTO_THRESHOLD = 0.7  # default maturity threshold for "auto"


# ------------------------------------------------------------------ beta quantile
@pytest.mark.parametrize("q", [0.0, 0.05, 0.2, 0.5, 0.8, 0.99, 1.0])
def test_beta_quantile_closed_forms(q: float) -> None:
    assert beta_quantile(q, 1, 1) == pytest.approx(q, abs=1e-6)  # uniform
    assert beta_quantile(q, 2, 1) == pytest.approx(math.sqrt(q), abs=1e-6)
    assert beta_quantile(q, 1, 2) == pytest.approx(1 - math.sqrt(1 - q), abs=1e-6)
    assert beta_quantile(q, 5, 1) == pytest.approx(q ** (1 / 5), abs=1e-6)
    assert beta_quantile(q, 1, 3) == pytest.approx(1 - (1 - q) ** (1 / 3), abs=1e-6)


@pytest.mark.parametrize("a", [0.5, 2, 7.5, 40])
def test_beta_quantile_symmetric(a: float) -> None:
    assert beta_quantile(0.5, a, a) == pytest.approx(0.5, abs=1e-6)
    assert beta_quantile(0.2, a, a) == pytest.approx(1 - beta_quantile(0.8, a, a), abs=1e-6)


def test_beta_quantile_known_value() -> None:
    # Beta(2, 2): CDF 3x^2 - 2x^3; at x = 0.2 the CDF is 0.104
    assert beta_quantile(0.104, 2, 2) == pytest.approx(0.2, abs=1e-6)


def test_beta_quantile_rejects_bad_input() -> None:
    for args in ((-0.1, 1, 1), (1.1, 1, 1), (0.5, 0, 1), (0.5, 1, -2), (math.nan, 1, 1)):
        with pytest.raises(ValueError):
            beta_quantile(*args)


@pytest.mark.parametrize(
    ("hits", "false_alarms", "expected"),
    [(6, 0, 0.58), (12, 0, 0.73), (22, 2, 0.76), (23, 20, 0.45)],
)
def test_spec_values_of_the_formula(hits: int, false_alarms: int, expected: float) -> None:
    assert beta_quantile(0.2, 1 + hits, 3 + false_alarms) == pytest.approx(expected, abs=0.01)


# ------------------------------------------------------------------ fixtures
def _ep(day: float, minutes: int, kind: str = "e") -> Episode:
    left = T0 + timedelta(days=day)
    return Episode(left, left + timedelta(minutes=minutes), kind, "w", "l")


def _mtr(ep: Episode) -> list[float]:
    return [
        (ep.returned_at - t).total_seconds() / 60 for t in landmarks(ep.left_at, ep.returned_at)
    ]


def _probs(ep: Episode, *, hit: bool, false_alarms: int = 0, lead: float = 60) -> list[float]:
    """Served probabilities: ``false_alarms`` short runs well before the window, then
    (if ``hit``) "on" from ``lead`` minutes before the arrival."""
    mtr = _mtr(ep)
    probs = [0.0] * len(mtr)
    early = [i for i, m in enumerate(mtr) if m > HORIZON + 20]
    for k in range(false_alarms):
        probs[early[2 * k]] = 1.0  # isolated "on" landmarks: one run each
    if hit:
        for i, m in enumerate(mtr):
            if m <= lead:
                probs[i] = 1.0
    return probs


def _record(ep: Episode, probs: list[float] | None, *, habit=None, hb=1.0, bb=2.0) -> ScoreRecord:  # type: ignore[no-untyped-def]
    n = len(landmarks(ep.left_at, ep.returned_at))
    return ScoreRecord(
        int(ep.left_at.timestamp()),
        n,
        hb,
        bb,
        None if probs is None else encode_served(probs),
        None if habit is None else encode_served(habit),
    )


def _history(spec: list[tuple[bool, int]], *, start_day: float = 0, minutes: int = 300):  # type: ignore[no-untyped-def]
    """One 5-hour absence per day; spec = [(hit, false alarms), ...]."""
    eps, recs = [], []
    for k, (hit, fa) in enumerate(spec):
        ep = _ep(start_day + k, minutes)
        eps.append(ep)
        recs.append(_record(ep, _probs(ep, hit=hit, false_alarms=fa)))
    return eps, recs


def _report(eps, recs, **kw) -> MaturityReport:  # type: ignore[no-untyped-def]
    kw.setdefault("tz", UTC)
    return maturity(recs, eps, THRESHOLD, HORIZON, **kw)


# ------------------------------------------------------------------ the report
@pytest.mark.parametrize(
    ("hits", "false_alarms", "expected"),
    [(6, 0, 0.58), (12, 0, 0.73), (22, 2, 0.76), (23, 20, 0.45)],
)
def test_spec_values_from_episodes(hits: int, false_alarms: int, expected: float) -> None:
    spec = [(True, 0)] * hits + [(False, 1)] * false_alarms
    eps, recs = _history(spec)
    r = _report(eps, recs)
    assert (r.hits, r.false_alarms, r.scored_absences) == (hits, false_alarms, len(spec))
    assert r.maturity == pytest.approx(expected, abs=0.01)
    assert r.coverage == pytest.approx(hits / len(spec))
    assert r.median_lead_minutes == pytest.approx(60)
    assert r.observed_days == len(spec)
    assert r.brier_skill == pytest.approx(0.5)


def test_no_records_is_zero_and_coverage_none() -> None:
    eps, _ = _history([(True, 0)] * 5)
    for recs in ([], None):
        r = _report(eps, recs or [])
        assert r.maturity == 0.0 and r.coverage is None and r.scored_absences == 0
        assert r.hits == 0 and r.false_alarms == 0
        assert r.median_lead_minutes is None and r.brier_skill is None
        assert r.observed_days == 5


def test_two_runs_in_one_absence_count_twice() -> None:
    eps, recs = _history([(True, 2), (False, 3)])
    r = _report(eps, recs)
    assert (r.hits, r.false_alarms, r.scored_absences) == (1, 5, 2)


def test_a_duplicated_record_counts_once() -> None:
    eps, recs = _history([(True, 0)] * 3)
    again = _record(eps[0], _probs(eps[0], hit=False, false_alarms=1))
    r = _report(eps, [*recs, again])
    assert (r.hits, r.false_alarms, r.scored_absences) == (2, 1, 3)


def test_window_is_the_last_60_scored_absences() -> None:
    eps, recs = _history([(False, 1)] * 10 + [(True, 0)] * 60)
    r = _report(eps, recs)
    assert (r.hits, r.false_alarms, r.scored_absences) == (60, 0, 60)
    small = _report(eps, recs, window=20)
    assert (small.hits, small.scored_absences) == (20, 20)


def test_short_absences_trips_and_unknown_records_are_not_scored() -> None:
    eps, recs = _history([(True, 0)] * 6)
    short = _ep(10, 80)  # not longer than the horizon
    recs.append(_record(short, [1.0] * len(_mtr(short))))
    trip = _ep(11, 300, "t")
    recs.append(_record(trip, _probs(trip, hit=False, false_alarms=2)))
    stray = _ep(12, 300)  # a record whose episode is not in the store
    recs.append(_record(stray, _probs(stray, hit=False, false_alarms=2)))
    r = _report([*eps, short, trip], recs)
    assert (r.hits, r.false_alarms, r.scored_absences) == (6, 0, 6)


def test_habit_replay_is_used_when_nothing_was_served() -> None:
    eps, _ = _history([(True, 0)] * 4)
    recs = [_record(ep, None, habit=_probs(ep, hit=True)) for ep in eps]
    r = _report(eps, recs)
    assert (r.hits, r.false_alarms, r.scored_absences) == (4, 0, 4)
    # served wins over the habit replay
    served_fa = [
        _record(ep, _probs(ep, hit=False, false_alarms=1), habit=_probs(ep, hit=True)) for ep in eps
    ]
    r = _report(eps, served_fa)
    assert (r.hits, r.false_alarms) == (0, 4)
    # neither: the absence cannot be scored
    r = _report(eps, [_record(ep, None) for ep in eps])
    assert r.scored_absences == 0 and r.coverage is None


def test_probability_length_mismatch_raises() -> None:
    ep = _ep(0, 300)
    bad = ScoreRecord(int(ep.left_at.timestamp()), 3, 0.0, 0.0, bytes(3))
    with pytest.raises(ValueError, match="landmarks"):
        _report([ep], [bad])


def test_lead_of_a_hit_started_one_landmark_early_is_not_penalised() -> None:
    eps = [_ep(k, 300) for k in range(6)]
    recs = [_record(ep, _probs(ep, hit=True, lead=HORIZON + 10)) for ep in eps]
    r = _report(eps, recs)
    assert (r.hits, r.false_alarms) == (6, 0)
    assert r.median_lead_minutes == pytest.approx(HORIZON + 10)


def test_constant_alarm_does_not_reach_auto() -> None:
    eps, recs = [], []
    for k in range(60):
        ep = _ep(k, 100 + (k * 97) % 500)  # absences of 100 .. 600 min
        eps.append(ep)
        recs.append(_record(ep, [1.0] * len(_mtr(ep))))
    r = _report(eps, recs)
    assert r.hits == r.scored_absences == 60 and r.coverage == 1.0
    long_ones = sum(e.duration >= timedelta(minutes=2 * HORIZON + 10) for e in eps)
    assert r.false_alarms == long_ones  # one per absence "on" a full horizon early
    assert r.maturity < AUTO_THRESHOLD - 0.1


def test_one_more_false_alarm_at_20_absences_moves_at_most_005() -> None:
    # Holds once most of the 20 absences are hits (>= 15); with few hits and no false
    # alarm yet the first one costs up to 0.067 (5 hits): early trust is fragile.
    for hits in range(15, 21):
        for fa in range(41):
            step = beta_quantile(0.2, 1 + hits, 3 + fa) - beta_quantile(0.2, 1 + hits, 4 + fa)
            assert 0.0 <= step <= 0.05
    eps, recs = _history([(True, 0)] * 20)
    eps2, recs2 = _history([(True, 0)] * 19 + [(True, 1)])
    a, b = _report(eps, recs), _report(eps2, recs2)
    assert b.false_alarms == a.false_alarms + 1 and 0 < a.maturity - b.maturity <= 0.05


# ------------------------------------------------------------------ invariance
def _two_halves(gap_days: float):  # type: ignore[no-untyped-def]
    first = [(True, 0)] * 15 + [(False, 1)] * 3
    second = [(True, 0)] * 10 + [(True, 1)] * 2
    e1, r1 = _history(first)
    e2, r2 = _history(second, start_day=len(first) + gap_days)
    return [*e1, *e2], [*r1, *r2]


@pytest.mark.parametrize("gap_days", [14, 300])
def test_empty_calendar_days_change_nothing(gap_days: int) -> None:
    eps, recs = _two_halves(0)
    gap_eps, gap_recs = _two_halves(gap_days)
    assert _report(gap_eps, gap_recs) == _report(eps, recs)
    # an excluded episode far in the future (no record, not routine) changes nothing
    far = _ep(len(eps) + gap_days + 365, 600, "x")
    assert _report([*eps, far], recs) == _report(eps, recs)


def test_a_14_day_trip_changes_nothing() -> None:
    eps, recs = _two_halves(0)
    last = eps[-1]
    trip = Episode(
        last.returned_at + timedelta(hours=2), last.returned_at + timedelta(days=14), "t", "w", "l"
    )
    assert _report([*eps, trip], recs) == _report(eps, recs)
    # a trip in the middle of the history, with the later absences moved after it
    e1, r1 = _history([(True, 0)] * 15 + [(False, 1)] * 3)
    mid = Episode(
        e1[-1].returned_at + timedelta(hours=2),
        e1[-1].returned_at + timedelta(days=14),
        "t",
        "w",
        "l",
    )
    e2, r2 = _history([(True, 0)] * 10 + [(True, 1)] * 2, start_day=18 + 15)
    assert _report([*e1, mid, *e2], [*r1, *r2]) == _report(eps, recs)


def test_report_changes_only_when_a_scored_absence_closes() -> None:
    eps, recs = _two_halves(0)
    before = _report(eps, recs)
    short = _ep(200, 60)  # not scorable: only the observed days move
    after = _report([*eps, short], [*recs, _record(short, [1.0] * len(_mtr(short)))])
    assert after.observed_days == before.observed_days + 1
    assert (after.maturity, after.hits, after.false_alarms, after.scored_absences) == (
        before.maturity,
        before.hits,
        before.false_alarms,
        before.scored_absences,
    )


def test_one_long_always_on_absence_is_a_bounded_step() -> None:
    eps, recs = _history([(True, 0)] * 60)
    before = _report(eps, recs)
    long = _ep(60, 20 * 60)  # 20 h, "on" throughout
    after = _report([*eps, long], [*recs, _record(long, [1.0] * len(_mtr(long)))])
    assert (after.hits, after.false_alarms, after.scored_absences) == (60, 1, 60)
    assert 0 < before.maturity - after.maturity <= 0.05


def test_observed_days_follow_the_local_timezone() -> None:
    late = Episode(
        datetime(2026, 3, 2, 23, 30, tzinfo=UTC),
        datetime(2026, 3, 3, 4, 0, tzinfo=UTC),
        "e",
        "w",
        "l",
    )
    early = Episode(
        datetime(2026, 3, 3, 5, 0, tzinfo=UTC),
        datetime(2026, 3, 3, 9, 0, tzinfo=UTC),
        "e",
        "w",
        "l",
    )
    assert _report([late, early], []).observed_days == 2  # UTC: 2 and 3 March
    rome = _report([late, early], [], tz=ZoneInfo("Europe/Rome"))
    assert rome.observed_days == 1  # both depart on 3 March local time


# ------------------------------------------- served Brier skill, q25 coverage (Task 13)
def _truth(ep: Episode) -> list[float]:
    return [1.0 if m <= HORIZON else 0.0 for m in _mtr(ep)]


def test_served_brier_skill_is_read_from_the_served_bytes() -> None:
    a, b = _ep(0, 300), _ep(1, 300)
    base = sum((0.5 - y) ** 2 for y in _truth(a))  # a duration baseline of 0.5 everywhere
    perfect = _record(a, _truth(a), bb=base)
    habit_only = _record(b, None, habit=_truth(b), bb=base)
    report = _report([a, b], [perfect, habit_only])
    assert report.served_brier_skill == pytest.approx(1.0)  # only the served record counts
    halves = _record(a, [0.5] * perfect.n, bb=base)
    assert _report([a], [halves]).served_brier_skill == pytest.approx(0.0, abs=1e-9)
    assert _report([b], [habit_only]).served_brier_skill is None


def test_arrival_q25_coverage_pools_the_landmark_counts() -> None:
    a, b, c = _ep(0, 300), _ep(1, 300), _ep(2, 300)
    recs = [
        replace(_record(a, _truth(a)), q25_hits=3, q25_n=10),
        replace(_record(b, _truth(b)), q25_hits=2, q25_n=10),
        _record(c, _truth(c)),  # nothing published: not counted
    ]
    assert _report([a, b, c], recs).arrival_q25_coverage == pytest.approx(0.25)
    assert _report([c], recs[2:]).arrival_q25_coverage is None

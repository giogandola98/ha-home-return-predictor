"""Survival core: the distribution, residual smoothing, long tail; arrival (ported)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from model_helpers import approach_fixes

from hrp_core import ModelConfig, ModelInput, PersonModel, PositionFix
from hrp_core.base import PresenceTransition
from hrp_core.clock import EvidenceClock
from hrp_core.experts import Situation, prepare
from hrp_core.survival import (
    GRID,
    ArrivalDistribution,
    Distribution,
    apply_evidence,
    first_arrival,
    from_residuals,
    long_tail,
)
from hrp_core.types import Episode

TZ = UTC
D0 = datetime(2026, 9, 1, 8, 0, tzinfo=TZ)


def _model(days: int = 60, hours: float = 10.0) -> PersonModel:
    """Every day: out at 08:00, back after ``hours``."""
    model = PersonModel(ModelConfig(timezone=TZ))
    transitions = []
    for i in range(days):
        transitions += [
            PresenceTransition(D0 + timedelta(days=i), False),
            PresenceTransition(D0 + timedelta(days=i, hours=hours), True),
        ]
    model.load_history(transitions)
    return model


def _arrival(model, left: datetime, now: datetime, fixes=(), last_fix=None):
    inp = ModelInput(now=now, is_home=False, left_at=left, fixes=fixes, last_fix=last_fix)
    pred = model.predict(inp)
    return pred, pred.distribution


def test_ten_hour_habit_gives_an_arrival_long_before_the_horizon() -> None:
    model = _model()
    left = D0 + timedelta(days=61)
    pred, dist = _arrival(model, left, left + timedelta(hours=7))
    assert pred.probability < 0.25  # the 90-min probability says nothing yet
    q25 = dist.quantile(0.25)
    assert 150 <= q25 <= 210  # 2.5-3.5 h ahead
    assert dist.quantile(0.5) == pytest.approx(180, abs=20)
    assert dist.source == "habit"
    # always in the future and monotone
    assert dist.cdf(0) == 0 and all(
        a <= b for a, b in zip(dist.values, dist.values[1:], strict=False)
    )


def test_arrival_moves_with_the_time_away() -> None:
    model = _model()
    left = D0 + timedelta(days=61)
    early = _arrival(model, left, left + timedelta(hours=2))[1].quantile(0.5)
    late = _arrival(model, left, left + timedelta(hours=9))[1].quantile(0.5)
    assert early == pytest.approx(480, abs=30) and late == pytest.approx(60, abs=20)


def test_trip_keeps_a_far_arrival_until_gps_evidence() -> None:
    model = _model()
    left = D0 + timedelta(days=61)
    for hours in (13, 24, 48, 90):
        _, dist = _arrival(model, left, left + timedelta(hours=hours))
        assert dist is not None
        q25 = dist.quantile(0.25)
        assert q25 is not None and q25 > 12 * 60, hours
    # approaching on the motorway: the mass the GPS adds over the habit prior (the
    # 90-min probability habit x GPS) moves onto the kinematic ETA
    now = left + timedelta(hours=90)
    pred, near = _arrival(model, left, now, fixes=approach_fixes(now, 20_000, 80, every=1.0))
    _, still = _arrival(model, left, now)
    assert near.source == "gps" and near.quantile(near.kinematic_mass / 2) < 30
    assert near.kinematic_mass > 0.03 and near.cdf(30) >= 0.03
    assert still.cdf(60) < 0.05
    assert near.cdf(60) == pytest.approx(pred.reason["probability_bayes"], abs=0.05)


def test_stationary_far_away_cannot_arrive_soon() -> None:
    model = _model()
    left = D0 + timedelta(days=61)
    now = left + timedelta(hours=9, minutes=30)  # habitually back within the hour
    fixes = [PositionFix(now - timedelta(minutes=m), 150_000.0, 20.0) for m in (25, 15, 5)]
    _, dist = _arrival(model, left, now, fixes=fixes)
    assert dist.cdf(45) == 0.0  # 150 km at 90 km/h: at least 100 min
    assert dist.min_minutes == pytest.approx(150 / 90 * 60, abs=1)
    assert dist.quantile(0.1) >= 100


def test_no_history_serves_the_tail() -> None:
    """Cold start: the long-absence tail (it was "no distribution" before 0.6.0)."""
    model = PersonModel(ModelConfig(timezone=TZ))
    now = D0 + timedelta(hours=1)
    pred, dist = _arrival(model, D0, now)
    assert dist is not None and pred.probability == dist.cdf(90.0)
    assert (
        dist.values
        == apply_evidence(
            long_tail(prepare([], None, TZ), Situation(D0, now, "w")), horizon_minutes=90.0
        ).values
    )
    at_home = ModelInput(now=now, is_home=True, left_at=None)
    assert model.predict(at_home).distribution is None


def _step(at_minutes: float) -> ArrivalDistribution:
    return ArrivalDistribution(tuple(0.0 if x < at_minutes else 1.0 for x in GRID))


def test_first_arrival_of_the_house() -> None:
    a, b = _step(60), _step(300)
    house = first_arrival([a, b])
    assert house.quantile(0.5) <= 60
    assert first_arrival([]) is None
    # independent: P(first <= t) = 1 - (1 - Fa)(1 - Fb)
    half = ArrivalDistribution(tuple(0.0 if x < 100 else 0.5 for x in GRID))
    both = first_arrival([half, half])
    assert both.cdf(200) == pytest.approx(0.75)


def test_evidence_truncation_and_kinematic_mass() -> None:
    base = ArrivalDistribution(tuple(min(x / 600.0, 1.0) for x in GRID))  # uniform 0-10 h
    moved = apply_evidence(base, horizon_minutes=90, pi=0.8, eta_minutes=20)
    assert moved.kinematic_mass == pytest.approx(0.8)
    assert moved.cdf(40) > 0.75
    cut = apply_evidence(base, horizon_minutes=90, min_minutes=120)
    assert cut.cdf(120) == 0.0 and cut.quantile(0.5) == pytest.approx(360, abs=10)
    assert cut.min_minutes == 120
    assert apply_evidence(base, horizon_minutes=90).values == base.values  # no evidence


def test_approach_moves_the_whole_in_horizon_mass_onto_the_eta() -> None:
    """Driving home: a return within the horizon is this trip, not the habit time."""
    # habits: half the mass at 80 min (inside the 90-min horizon), half at 8 h
    base = ArrivalDistribution(tuple(0.0 if x < 80 else (0.5 if x < 480 else 1.0) for x in GRID))
    new = apply_evidence(base, horizon_minutes=90, pi=0.6, eta_minutes=20)
    assert new.kinematic_mass == pytest.approx(0.6)
    assert new.quantile(0.5) < 35
    assert new.cdf(90) == pytest.approx(0.6, abs=0.01)  # P(within horizon) = pi
    assert new.quantile(0.9) == pytest.approx(480, abs=15)  # the rest keeps the habits
    # no kinematic ETA: the habit shape, rescaled to pi inside the horizon
    still = apply_evidence(base, horizon_minutes=90, pi=0.4)
    assert still.kinematic_mass == 0.0
    assert still.cdf(90) == pytest.approx(0.4)
    assert still.quantile(0.3) == pytest.approx(80, abs=5)
    assert still.quantile(0.9) == pytest.approx(480, abs=15)


def test_published_probability_is_the_value_at_the_horizon() -> None:
    """A16 on the formula: F(H) = pi exactly, with or without an ETA, unless the
    feasibility bound removes the horizon."""
    base = ArrivalDistribution(tuple(min(x / 600.0, 1.0) for x in GRID))
    for h in (45.0, 90.0, 95.0, 180.0):  # the horizon option moves in 5-min steps (grid)
        for eta in (None, 10.0):
            dist = apply_evidence(base, horizon_minutes=h, pi=0.37, eta_minutes=eta)
            assert dist.cdf(h) == pytest.approx(0.37, abs=0.002), (h, eta)
    # an ETA beyond the horizon: only the kinematic mass inside it counts
    late = apply_evidence(base, horizon_minutes=45, pi=0.37, eta_minutes=60)
    assert late.cdf(45) < 0.37 / 2
    assert apply_evidence(base, horizon_minutes=90, pi=0.9, min_minutes=100).cdf(90) == 0.0


# --- survival core (Task 11) ---


def _dist(f) -> Distribution:
    return Distribution(tuple(f(x) for x in GRID))


def _ep(left: datetime, minutes: float) -> Episode:
    return Episode(left, left + timedelta(minutes=minutes), "e", "w", "l")


def _situation(left: datetime, minutes: float) -> Situation:
    return Situation(left, left + timedelta(minutes=minutes), "w")


def _tail() -> Distribution:
    return long_tail(prepare([], None, TZ), _situation(D0, 30))


def test_grid_shape() -> None:
    assert GRID[0] == 0.0 and GRID[1] == 5.0 and GRID[288] == 1440.0
    assert GRID[289] == 1470.0 and GRID[-1] == 14 * 1440.0
    assert all(a < b for a, b in zip(GRID, GRID[1:], strict=False))


def test_residual_distribution_is_monotone_from_zero() -> None:
    d = from_residuals([(60.0, 1.0), (300.0, 2.0)], _tail())
    assert d.cdf(0) == 0.0 and d.values[0] == 0.0
    assert all(a <= b for a, b in zip(d.values, d.values[1:], strict=False))
    assert 0.0 <= d.values[-1] <= 1.0


def test_empty_residuals_equal_the_tail() -> None:
    tail = _tail()
    assert from_residuals([], tail).values == tail.values
    assert from_residuals([(-5.0, 1.0), (30.0, 0.0)], tail).values == tail.values


def test_single_residual_of_60_has_its_median_near_60() -> None:
    d = from_residuals([(60.0, 1000.0)], _tail())  # heavy: the tail barely counts
    assert 55 <= d.quantile(0.5) <= 65


def test_pseudo_weight_pulls_a_thin_residual_set_toward_the_tail() -> None:
    tail = _tail()
    thin = from_residuals([(60.0, 0.1)], tail)
    thick = from_residuals([(60.0, 100.0)], tail)
    assert thin.cdf(60) < thick.cdf(60)
    assert thin.cdf(60) == pytest.approx((0.1 * 0.5 + 1.5 * tail.cdf(60)) / 1.6, abs=0.02)


def test_truncate_zeroes_up_to_the_bound_and_renormalises() -> None:
    d = _dist(lambda x: min(x / 600.0, 1.0))
    t = d.truncate(120)
    assert t.cdf(120) == 0.0
    assert t.cdf(360) == pytest.approx((360 - 120) / (600 - 120), abs=0.01)
    assert t.values[-1] == pytest.approx(1.0)
    assert d.truncate(0).values == d.values
    # everything before the bound: all mass lands right after it
    assert _dist(lambda x: 1.0 if x >= 5 else 0.0).truncate(60).cdf(60) == 0.0


def test_mix_is_the_weighted_mean_pointwise() -> None:
    a = _dist(lambda x: min(x / 300.0, 1.0))
    b = _dist(lambda x: min(x / 1000.0, 1.0))
    m = a.mix([b], [1.0, 3.0])
    for x, va, vb, vm in zip(GRID, a.values, b.values, m.values, strict=True):
        assert vm == pytest.approx((va + 3 * vb) / 4, abs=1e-12), x
    with pytest.raises(ValueError):
        a.mix([b], [1.0])
    with pytest.raises(ValueError):
        a.mix([b], [0.0, 0.0])


def test_long_tail_works_with_an_empty_history() -> None:
    tail = long_tail(prepare([], None, TZ), _situation(D0, 600))
    assert tail.cdf(0) == 0.0 and 0.0 < tail.values[-1] < 1.0
    assert all(a <= b for a, b in zip(tail.values, tail.values[1:], strict=False))
    # a trip-length absence without any habit: return hazard falls with elapsed time
    short = long_tail(prepare([], None, TZ), _situation(D0, 30))
    far = long_tail(prepare([], None, TZ), _situation(D0, 3000))
    assert short.cdf(1440) > far.cdf(1440)


def test_long_tail_follows_the_habitual_arrival_time_of_day() -> None:
    eps = [_ep(D0 + timedelta(days=i), 600) for i in range(40)]  # out 08:00, back 18:00
    hist = prepare(eps, EvidenceClock(eps, TZ), TZ)
    left = D0 + timedelta(days=41)
    tail = long_tail(hist, _situation(left, 60))  # 09:00
    assert tail.cdf(4 * 60) < 0.12  # little by 13:00
    assert tail.cdf(11 * 60) > 0.9  # mass by 20:00


def test_long_tail_ignores_absences_not_yet_closed_at_now() -> None:
    left = D0 + timedelta(days=5)
    eps = [_ep(D0 + timedelta(days=i), 600) for i in range(5)] + [_ep(left, 600)]
    hist = prepare(eps, None, TZ)
    sit = _situation(left, 120)  # the last episode ends after "now"
    without = prepare(eps[:-1], None, TZ)
    assert long_tail(hist, sit).values == pytest.approx(long_tail(without, sit).values)


def test_elapsed_time_is_real_time_across_dst() -> None:
    from zoneinfo import ZoneInfo

    rome = ZoneInfo("Europe/Rome")
    left = datetime(2026, 3, 28, 22, 0, tzinfo=rome)
    now = datetime(2026, 3, 29, 8, 0, tzinfo=rome)  # spring forward: 9 h elapsed
    hist = prepare([], None, rome)
    a = long_tail(hist, Situation(left, now, "r"))
    b = long_tail(hist, Situation(left.astimezone(UTC), now.astimezone(UTC), "r"))
    assert a.values == b.values


def test_arrival_distribution_is_a_distribution() -> None:
    a = ArrivalDistribution(tuple(min(x / 600.0, 1.0) for x in GRID))
    assert isinstance(a, Distribution) and a.truncate(60).cdf(60) == 0.0
    cut = a.truncate(60)
    assert type(cut) is Distribution  # kinematic fields do not survive a truncation
    assert not hasattr(cut, "source") and not hasattr(cut, "kinematic_mass")
    assert a.mix([a], [1, 1]).cdf(300) == pytest.approx(0.5)


def test_the_travel_bound_is_a_gps_source_only_when_it_bites() -> None:
    """M-a: a known distance whose bound removes no habit mass leaves the source habit."""
    from hrp_core.survival import first_arrival

    base = ArrivalDistribution(tuple(0.0 if x < 80 else (0.5 if x < 480 else 1.0) for x in GRID))
    loose = apply_evidence(base, horizon_minutes=90, min_minutes=30)  # habit cdf(30) = 0
    assert loose.min_minutes == 30 and loose.source == "habit"
    tight = apply_evidence(base, horizon_minutes=90, min_minutes=120)  # cuts the 80-min mass
    assert tight.source == "gps"
    assert first_arrival([loose, loose]).source == "habit"
    assert first_arrival([loose, tight]).source == "gps"

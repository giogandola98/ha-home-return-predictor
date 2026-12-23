"""House aggregation (spec §4.8): co-arrival share, co-location, the house distribution."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import pytest

from hrp_core import ModelConfig, ModelInput, PersonModel, PositionFix
from hrp_core.base import PresenceTransition
from hrp_core.evaluation import (
    A12_BRIER_MARGIN,
    A12_RHO_TOLERANCE,
    HouseReplay,
    house_checks,
    replay_house,
)
from hrp_core.house import (
    CO_ARRIVAL_WINDOW_MINUTES,
    COLOCATED_DISTANCE_M,
    CoArrival,
    co_arrival_from_episodes,
    colocated_pairs,
    house_distribution,
)
from hrp_core.survival import GRID, ArrivalDistribution, Distribution, first_arrival
from hrp_core.synthetic import DEFAULT_TZ, couple_scenario_pair

T0 = datetime(2026, 9, 1, 17, 0, tzinfo=UTC)
M_PER_DEG = 111_195.0  # metres per degree of latitude (and of longitude at the equator)


def _ramp(start: float, end: float, top: float = 1.0) -> ArrivalDistribution:
    """CDF rising linearly from 0 at ``start`` to ``top`` at ``end`` minutes."""
    values = [0.0 if x <= start else top * min((x - start) / (end - start), 1.0) for x in GRID]
    return ArrivalDistribution(tuple(values))


A, B, C = _ramp(10, 200), _ramp(60, 600, 0.9), _ramp(0, 1000, 0.7)


# ----------------------------------------------------------------- CoArrival
def test_co_arrival_prior_is_one_third() -> None:
    assert CoArrival().rho() == pytest.approx(1 / 3)
    assert CoArrival(joint=4, total=7).rho() == pytest.approx(5 / 10)


def test_co_arrival_counts_a_second_arrival_within_five_minutes() -> None:
    co = CoArrival()
    co.observe(T0, [T0 + timedelta(minutes=4)])
    assert (co.joint, co.total) == (1, 1)
    co.observe(T0, [T0 + timedelta(minutes=CO_ARRIVAL_WINDOW_MINUTES)])  # edge: joint
    co.observe(T0, [T0 + timedelta(minutes=6), None])
    co.observe(T0, [None])
    assert (co.joint, co.total) == (2, 4)
    assert co.rho() == pytest.approx(3 / 7)


def test_co_arrival_without_another_person_away_is_not_an_observation() -> None:
    co = CoArrival(joint=1, total=2)
    co.observe(T0, [])
    assert (co.joint, co.total) == (1, 2)


def test_co_arrival_round_trip_and_corrupt_blocks() -> None:
    co = CoArrival(joint=3, total=9)
    block = co.to_dict()
    assert block == {"j": 3, "n": 9}
    assert CoArrival.from_dict(json.loads(json.dumps(block))) == co
    for bad in (
        None,
        [],
        {"j": 5, "n": 2},
        {"j": -1, "n": 2},
        {"j": "1", "n": 2},
        {"j": True, "n": 2},
        {"j": 1.5, "n": 2},
        {"n": 3},
        {"j": 10**400, "n": 2},
    ):
        assert CoArrival.from_dict(bad) == CoArrival(), bad


# ------------------------------------------------------ house_distribution
def test_rho_zero_is_the_independent_first_arrival() -> None:
    house = house_distribution({"a": A, "b": B, "c": C}, 0.0, set())
    for i, _ in enumerate(GRID):
        expected = 1.0 - (1.0 - A.values[i]) * (1.0 - B.values[i]) * (1.0 - C.values[i])
        assert house.values[i] == pytest.approx(expected, abs=1e-12)
    assert house.values == first_arrival([A, B, C]).values


def test_rho_one_is_the_pointwise_maximum() -> None:
    house = house_distribution({"a": A, "b": B, "c": C}, 1.0, set())
    for i, _ in enumerate(GRID):
        assert house.values[i] == pytest.approx(max(A.values[i], B.values[i], C.values[i]))


def test_rho_mixes_the_two_linearly() -> None:
    rho = 0.4
    house = house_distribution({"a": A, "b": B}, rho, set())
    ind = house_distribution({"a": A, "b": B}, 0.0, set())
    top = house_distribution({"a": A, "b": B}, 1.0, set())
    for i, _ in enumerate(GRID):
        assert house.values[i] == pytest.approx((1 - rho) * ind.values[i] + rho * top.values[i])
    assert house.cdf(90) == pytest.approx((1 - rho) * ind.cdf(90) + rho * top.cdf(90))


def test_two_colocated_persons_are_treated_as_one() -> None:
    pair = {frozenset({"a", "b"})}
    ab = Distribution(tuple(max(x, y) for x, y in zip(A.values, B.values, strict=True)))
    assert house_distribution({"a": A, "b": B}, 0.0, pair).values == pytest.approx(ab.values)
    # with a third person away the pair is one unit of the aggregation
    three = house_distribution({"a": A, "b": B, "c": C}, 0.3, pair)
    two = house_distribution({"ab": ab, "c": C}, 0.3, set())
    assert three.values == pytest.approx(two.values)


def test_colocated_pairs_chain_into_one_group_and_unknown_names_are_ignored() -> None:
    chain = {frozenset({"a", "b"}), frozenset({"b", "c"}), frozenset({"c", "zz"})}
    house = house_distribution({"a": A, "b": B, "c": C}, 0.0, chain)
    assert house.values == pytest.approx(
        house_distribution({"a": A, "b": B, "c": C}, 1, set()).values
    )


def test_house_distribution_validates_and_keeps_the_gps_fields() -> None:
    with pytest.raises(ValueError):
        house_distribution({}, 0.5, set())
    gps = ArrivalDistribution(A.values, kinematic_mass=0.6, min_minutes=12.0, bound_mass=0.02)
    house = house_distribution({"a": gps, "b": B}, 2.0, set())  # rho clamped to 1
    assert house.values == pytest.approx(house_distribution({"a": gps, "b": B}, 1.0, set()).values)
    assert house.kinematic_mass == 0.6 and house.source == "gps"
    assert house_distribution({"a": A}, math.nan, set()).values == A.values  # one unit


# ------------------------------------------------------------ co-location
def _fix(minutes: float, north_m: float, east_m: float = 0.0, acc: float = 10.0) -> PositionFix:
    return PositionFix(
        ts=T0 + timedelta(minutes=minutes),
        distance_m=math.hypot(north_m, east_m),
        accuracy_m=acc,
        latitude=north_m / M_PER_DEG,
        longitude=east_m / M_PER_DEG,
    )


def _drive(
    start_m: float, kmh: float, minutes: list[float], east_m: float = 0.0
) -> list[PositionFix]:
    """Driving south towards home (the origin) at ``kmh``."""
    return [_fix(t, start_m - kmh / 60.0 * 1000.0 * t, east_m) for t in minutes]


def test_two_moving_persons_within_300_m_are_colocated() -> None:
    now = T0 + timedelta(minutes=10)
    tracks = {
        "a": _drive(9_000, 50, [0, 3, 6, 9, 10]),
        "b": _drive(9_100, 50, [1, 4, 7, 9.5]),  # 100 m behind, other report times
        "c": _drive(30_000, 50, [0, 5, 10]),
    }
    assert colocated_pairs(tracks, now) == {frozenset({"a", "b"})}


def test_colocation_needs_both_moving_close_and_fresh() -> None:
    now = T0 + timedelta(minutes=10)
    parked = [_fix(t, 9_000) for t in (0, 4, 8, 10)]
    assert colocated_pairs({"a": _drive(9_000, 50, [0, 5, 10]), "b": parked}, now) == set()
    both_parked = {"a": parked, "b": [_fix(t, 9_050) for t in (1, 5, 9)]}
    assert colocated_pairs(both_parked, now) == set()  # same place, not moving: no car
    apart = {"a": _drive(9_000, 50, [0, 5, 10]), "b": _drive(9_000, 50, [0, 5, 10], east_m=400)}
    assert colocated_pairs(apart, now) == set()
    near = {"a": _drive(9_000, 50, [0, 5, 10]), "b": _drive(9_000, 50, [0, 5, 10], east_m=250)}
    assert colocated_pairs(near, now) == {frozenset({"a", "b"})}
    assert COLOCATED_DISTANCE_M == 300.0
    stale = T0 + timedelta(minutes=45)
    assert colocated_pairs(near, stale) == set()


def test_colocation_ignores_inaccurate_fixes_and_fixes_without_coordinates() -> None:
    now = T0 + timedelta(minutes=10)
    a = _drive(9_000, 50, [0, 5, 10])
    junk = [_fix(t, 9_000 - 833 * t, acc=600) for t in (0, 5, 10)]
    assert colocated_pairs({"a": a, "b": junk}, now) == set()
    bare = [PositionFix(f.ts, f.distance_m, f.accuracy_m) for f in a]
    assert colocated_pairs({"a": a, "b": bare}, now) == set()
    assert colocated_pairs({"a": a}, now) == set()


def test_coordinates_stay_out_of_repr() -> None:
    fix = _fix(0, 12_345.678, 9_876.5)
    assert str(fix.latitude) not in repr(fix) and str(fix.longitude) not in repr(fix)
    assert fix == PositionFix(fix.ts, fix.distance_m, fix.accuracy_m)  # runtime-only fields


# --------------------------------------------------- warm-up from episodes
def _ep(left_h: float, back_h: float) -> tuple[float, float, str]:
    base = T0.timestamp()
    return base + left_h * 3600.0, base + back_h * 3600.0, "e"


def test_co_arrival_from_stored_episodes() -> None:
    episodes = {
        "a": [_ep(0, 8), _ep(24, 32), _ep(48, 50), _ep(72, 80)],
        "b": [_ep(1, 8.05), _ep(25, 34), _ep(49, 49.5), _ep(73, 79)],
    }
    co = co_arrival_from_episodes(episodes, until=T0 + timedelta(days=30))
    # day 0: a back, b 3 min later (joint); day 1: a back 2 h before b; day 2: the house
    # is not empty when a comes back (b back first: b's first arrival, a 30 min later);
    # day 3: b first, a 1 h later
    assert (co.joint, co.total) == (1, 4)
    early = co_arrival_from_episodes(episodes, until=T0 + timedelta(hours=33))
    assert (early.joint, early.total) == (1, 2)  # only first arrivals before ``until``
    trips = {"a": [(*_ep(0, 8)[:2], "x")], "b": [_ep(1, 8.05)]}
    assert co_arrival_from_episodes(trips, until=T0 + timedelta(days=1)).total == 0
    assert co_arrival_from_episodes({"a": episodes["a"]}, until=T0 + timedelta(days=9)).total == 0


def test_a_pair_that_left_together_is_no_co_arrival_observation() -> None:
    """Fix round 1: left within 5 min of each other = the same car (no GPS needed)."""
    episodes = {"a": [_ep(0, 8), _ep(24, 32)], "b": [_ep(0.05, 8.03), _ep(25, 32.05)]}
    co = co_arrival_from_episodes(episodes, until=T0 + timedelta(days=3))
    assert (co.joint, co.total) == (1, 1)  # day 0 left together: not counted


# -------------------------------------------------------------- privacy
def test_coordinates_never_reach_the_stored_blocks() -> None:
    tz = UTC
    model = PersonModel(ModelConfig(timezone=tz))
    left = T0 - timedelta(hours=1)
    model.observe_transition(PresenceTransition(left, False))
    fixes = _drive(12_345.6789, 40, [0, 3, 6, 9], east_m=3_210.987)
    coords = {f"{f.latitude}" for f in fixes} | {f"{f.longitude}" for f in fixes}
    now = T0 + timedelta(minutes=10)
    inp = ModelInput(now=now, is_home=False, left_at=left, fixes=tuple(fixes), last_fix=fixes[-1])
    model.observe_gps(inp, model.predict(inp))
    model.resolve(now, False)
    model.observe_transition(PresenceTransition(now + timedelta(minutes=20), True))
    model.resolve(now + timedelta(minutes=40), True)
    text = json.dumps(model.to_dict())
    text += json.dumps(CoArrival(1, 2).to_dict())
    for value in coords:
        assert value[:9] not in text


# ------------------------------------------------------------------ A12
@pytest.fixture(scope="module")
def couple_replay():
    """The couple scenario (seed 1) replayed as a house: ~80 s CPU, shared."""
    result = replay_house(couple_scenario_pair(1), ModelConfig(timezone=DEFAULT_TZ))
    print(
        f"A12 rho learnt {result.rho:.3f} true {result.true_rho:.3f} "
        f"({result.co_total} / {result.true_total} first arrivals); Brier learnt "
        f"{result.brier:.4f}, rho 0 {result.brier_zero:.4f}, rho 1 {result.brier_one:.4f}; "
        f"q25 coverage {result.coverage:.3f} (informative)"
    )
    return result


def test_a12a_the_learnt_rho_tracks_the_true_co_arrival_rate(couple_replay) -> None:
    """A12a (fix round 2): within 0.05 of the rate of the timelines, same definition
    (first arrivals into the empty house, the other within 5 min, not in the same car)."""
    r = couple_replay
    assert r.co_total > 20 and r.true_total > 20
    assert abs(r.rho - r.true_rho) <= A12_RHO_TOLERANCE


def test_a12b_the_learnt_rho_scores_no_worse_than_either_extreme(couple_replay) -> None:
    """A12b (fix round 2): Brier of F(H) against the house outcome, same steps, no
    worse than the better of rho 0 and rho 1 (no margin)."""
    r = couple_replay
    assert r.brier_n > 3000
    assert r.brier <= min(r.brier_zero, r.brier_one) + A12_BRIER_MARGIN


def test_a12_checks_discriminate() -> None:
    good = HouseReplay(
        co_joint=5,
        co_total=97,
        true_joint=5,
        true_total=100,
        brier_n=10,
        brier_sum=1.0,
        brier_zero_sum=1.0,
        brier_one_sum=2.0,
    )
    assert all(c.ok for c in house_checks([(1, good)]))
    off = HouseReplay(
        co_joint=40,
        co_total=97,
        true_joint=5,
        true_total=100,
        brier_n=10,
        brier_sum=1.5,
        brier_zero_sum=1.0,
        brier_one_sum=2.0,
    )
    assert [c.ok for c in house_checks([(1, off)])] == [False, False]


FORCED_DAYS = 60  # enough first arrivals, a third of the full replay's time


@pytest.mark.parametrize("forced", [0.0, 1.0])
def test_a12_rejects_a_forced_rho(forced: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate discriminates: a replay whose learner always serves ``forced`` (test
    hook on ``CoArrival.rho``) fails A12a; rho 1 also fails A12b (rho 0 ties B0)."""
    monkeypatch.setattr(CoArrival, "rho", lambda self: forced)
    r = replay_house(
        couple_scenario_pair(1), ModelConfig(timezone=DEFAULT_TZ), until_days=FORCED_DAYS
    )
    assert r.rho == forced and r.true_total > 20
    rho_check, brier_check = house_checks([(1, r)])
    assert not rho_check.ok
    if forced == 1.0:
        assert r.brier == r.brier_one > r.brier_zero
        assert not brier_check.ok


def test_pooled_rho_comes_from_the_pooled_counts() -> None:
    a = HouseReplay(co_joint=1, co_total=10, true_joint=1, true_total=10)
    b = HouseReplay(co_joint=9, co_total=10, true_joint=9, true_total=10)
    both = a + b
    assert both.rho == CoArrival(10, 20).rho() and both.true_rho == 0.5

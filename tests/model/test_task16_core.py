"""Task 16 (Phase 5): day-type sources, on-trip, the announced return, exclusions."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from model_helpers import CONFIG, TZ, local, next_weekday

from hrp_core import ModelInput, PersonModel, PositionFix
from hrp_core.base import PresenceTransition
from hrp_core.daytype import day_type, is_rest_day
from hrp_core.house import (
    COLOCATION_MAX_AGE_MINUTES,
    CoArrivalLearner,
    announced_distribution,
)
from hrp_core.model import ON_TRIP_FEASIBILITY_MINUTES


# ------------------------------------------------------------------ day types
def test_a_workday_sensor_off_is_a_rest_day() -> None:
    assert is_rest_day(events=(), workdays=(False,)) is True
    assert is_rest_day(events=(), workdays=(True,)) is False
    assert is_rest_day(events=(), workdays=(None,)) is False  # unknown: says nothing
    assert is_rest_day(events=(), workdays=()) is False


def test_calendars_and_sensors_are_ored() -> None:
    assert is_rest_day(events=(False, True), workdays=(True,)) is True
    assert is_rest_day(events=(False, False), workdays=(True, False)) is True
    assert is_rest_day(events=(False, False), workdays=(True, True)) is False


def test_a_rest_flag_stamps_a_weekday_departure_r() -> None:
    monday = next_weekday(date(2026, 9, 1), 0)
    left = local(monday, 8 * 60)
    assert day_type(left, TZ, is_rest_day(events=(), workdays=(False,))) == "r"
    assert day_type(left, TZ, is_rest_day(events=(), workdays=(True,))) == "w"


# ------------------------------------------------------------------ on trip
def _away(model: PersonModel, left: datetime, now: datetime, fixes=()) -> ModelInput:
    model.observe_transition(PresenceTransition(left - timedelta(hours=1), True))
    model.observe_transition(PresenceTransition(left, False))
    return ModelInput(now=now, is_home=False, left_at=left, fixes=tuple(fixes))


def test_on_trip_after_the_trip_hours() -> None:
    left = datetime(2026, 9, 1, 8, tzinfo=UTC)
    model = PersonModel(CONFIG)
    trip_min = CONFIG.trip_absence_hours * 60
    before = model.predict(_away(model, left, left + timedelta(minutes=trip_min - 10)))
    assert before.reason["on_trip"] is False
    after = model.predict(_away(PersonModel(CONFIG), left, left + timedelta(minutes=trip_min + 1)))
    assert after.reason["on_trip"] is True


def test_on_trip_when_home_is_more_than_six_hours_away() -> None:
    left = datetime(2026, 9, 1, 8, tzinfo=UTC)
    now = left + timedelta(hours=2)
    # 90 km/h straight line: 6 h = 540 km
    km = ON_TRIP_FEASIBILITY_MINUTES / 60 * 90
    near = [PositionFix(now - timedelta(minutes=1), (km - 20) * 1000, 15.0)]
    far = [PositionFix(now - timedelta(minutes=1), (km + 20) * 1000, 15.0)]
    model = PersonModel(CONFIG)
    assert model.predict(_away(model, left, now, near)).reason["on_trip"] is False
    model = PersonModel(CONFIG)
    assert model.predict(_away(model, left, now, far)).reason["on_trip"] is True


def test_on_trip_by_the_bound_does_not_flap_as_the_fix_ages() -> None:
    """Fix round 1, Minor 1: the bound is judged at the fix time; only a new fix that
    brings it under 6 h turns the trip off."""
    left = datetime(2026, 9, 1, 8, tzinfo=UTC)
    fix_at = left + timedelta(hours=1)
    far = PositionFix(fix_at, 600_000.0, 15.0)  # 6.7 h at 90 km/h
    model = PersonModel(CONFIG)
    _away(model, left, fix_at)
    for hours in (0, 1, 3, 8):  # no new fix: the age would put the bound under 6 h
        now = fix_at + timedelta(hours=hours)
        inp = ModelInput(now=now, is_home=False, left_at=left, fixes=(), last_fix=far)
        assert model.predict(inp).reason["on_trip"] is True, hours
    near = PositionFix(fix_at + timedelta(hours=8), 300_000.0, 15.0)
    now = near.ts + timedelta(minutes=1)
    inp = ModelInput(now=now, is_home=False, left_at=left, fixes=(near,), last_fix=near)
    assert model.predict(inp).reason["on_trip"] is False


def test_an_include_without_the_stash_owes_the_replay() -> None:
    """Fix round 1, I1: after a 0.7.0 round trip the stash is gone; include leaves the
    window to the replay (needs_rescore), which rebuilds the records."""
    model, now = _scored_model()
    start, end = now - timedelta(days=3, hours=1), now + timedelta(days=2)
    model.exclude(start, end)
    model.rescore()
    data = model.to_dict()
    plain = {**data, "scores": {k: v for k, v in data["scores"].items() if k != "x"}}
    model = PersonModel.from_dict(plain, CONFIG, window=20)
    model.include(start, end)
    assert model.needs_rescore()
    model.rescore()
    included = {int(e.left_at.timestamp()) for e in model.store.all() if start <= e.left_at < end}
    assert included <= {r.index for r in model.records()}


def test_at_home_is_never_on_trip() -> None:
    model = PersonModel(CONFIG)
    now = datetime(2026, 9, 1, 8, tzinfo=UTC)
    pred = model.predict(ModelInput(now=now, is_home=True, left_at=None))
    assert pred.reason.get("on_trip", False) is False


# --------------------------------------------------------- announced return
def test_announced_distribution_is_a_step_at_the_announced_time() -> None:
    dist = announced_distribution(1234.5)
    assert dist.source == "announced"
    assert dist.cdf(1234.4) == 0.0
    assert dist.cdf(1234.5) == 1.0
    for q in (0.1, 0.25, 0.5, 0.9, 1.0):
        assert dist.quantile(q) == 1234.5
    assert dist.cdf(0) == 0.0


def test_announced_distribution_beyond_the_grid() -> None:
    dist = announced_distribution(40 * 24 * 60.0)
    assert dist.quantile(0.5) == 40 * 24 * 60.0
    assert dist.cdf(90) == 0.0


def test_announced_distribution_rejects_the_past() -> None:
    with pytest.raises(ValueError):
        announced_distribution(0.0)


# --------------------------------------------------------- co-arrival minors
def test_seen_together_prunes_old_sightings_of_the_pair_seen_now() -> None:
    learner = CoArrivalLearner(until=0.0)
    pair = frozenset({"a", "b"})
    step = 120.0
    for i in range(2000):  # a long co-located absence, updates every 2 min
        learner.seen_together({pair}, 1000.0 + i * step)
    now = 1000.0 + 1999 * step
    kept = learner.together[pair]
    assert min(kept) >= now - COLOCATION_MAX_AGE_MINUTES * 60.0
    assert len(kept) <= COLOCATION_MAX_AGE_MINUTES * 60.0 / step + 1
    # the sightings that matter for an arrival now are still there
    assert learner._colocated("a", now)


# ------------------------------------------------------------- exclusions
def _routine(days: int, now: datetime) -> list[PresenceTransition]:
    out = []
    for i in range(days, 0, -1):
        left = now - timedelta(days=i)
        out += [
            PresenceTransition(left, False),
            PresenceTransition(left + timedelta(hours=8), True),
        ]
    return out


def _live_absence(model: PersonModel, left: datetime, hours: float) -> None:
    """One absence observed live, with the served probability at every landmark."""
    model.observe_transition(PresenceTransition(left, False))
    t = left + timedelta(minutes=10)
    back = left + timedelta(hours=hours)
    while t < back:
        inp = ModelInput(now=t, is_home=False, left_at=left)
        model.observe_landmark(t, model.predict(inp).probability)
        t += timedelta(minutes=10)
    model.observe_transition(PresenceTransition(back, True))
    model.resolve(back + timedelta(minutes=10), True)


def _scored_model() -> tuple[PersonModel, datetime]:
    now = datetime(2026, 11, 2, 7, tzinfo=UTC)
    model = PersonModel(CONFIG, window=20)
    model.load_history(_routine(40, now))
    _live_absence(model, now, 8.5)
    _live_absence(model, now + timedelta(days=1), 7.5)
    return model, now


def _state(model: PersonModel) -> tuple:
    report = model.maturity(0.6)
    return (model.records(), report, model.store.all(), model.weights)


def test_exclude_removes_the_episodes_from_the_scores_and_the_maturity() -> None:
    model, now = _scored_model()
    before = _state(model)
    start, end = now - timedelta(days=3, hours=1), now + timedelta(days=2)
    excluded = {int(e.left_at.timestamp()) for e in model.store.all() if start <= e.left_at < end}
    assert model.exclude(start, end) == len(excluded) == 5
    assert not excluded & {r.index for r in model.records()}
    assert model.needs_rescore()  # an older absence enters the window
    model.rescore()
    assert not model.needs_rescore()
    assert not excluded & {r.index for r in model.records()}
    after = model.maturity(0.6)
    assert after.scored_absences == before[1].scored_absences  # window refilled
    assert after != before[1]
    assert model.episode_counts()["x"] == 5


def test_include_restores_the_previous_values_exactly() -> None:
    model, now = _scored_model()
    before = _state(model)
    start, end = now - timedelta(days=3, hours=1), now + timedelta(days=2)
    model.exclude(start, end)
    model.rescore()
    assert model.include(start, end) == 5
    assert not model.needs_rescore()
    assert _state(model) == before
    served = [r for r in model.records() if r.served is not None]
    assert len(served) == 2  # the live records kept their served bytes


def test_include_after_a_restart_restores_the_previous_values_exactly() -> None:
    model, now = _scored_model()
    before = _state(model)
    start, end = now - timedelta(days=3, hours=1), now + timedelta(days=2)
    model.exclude(start, end)
    model.rescore()
    model = PersonModel.from_dict(model.to_dict(), CONFIG, window=20)
    assert not model.needs_rescore()
    model.include(start, end)
    assert _state(model) == before


def test_a_block_without_the_stash_keeps_the_same_window() -> None:
    """The stash is an extra key of ``scores`` (what a 0.7.0 save drops): without it,
    the window loads unchanged (the cross-version check runs on archived cores)."""
    model, now = _scored_model()
    model.exclude(now - timedelta(days=3, hours=1), now + timedelta(days=2))
    model.rescore()
    data = model.to_dict()
    assert "x" in data["scores"]
    plain = {**data, "scores": {k: v for k, v in data["scores"].items() if k != "x"}}
    restored = PersonModel.from_dict(plain, CONFIG, window=20)
    assert restored.records() == model.records()


def test_exclusions_leave_the_gps_warm_up_out() -> None:
    model, now = _scored_model()
    model.exclude(now - timedelta(days=50), now + timedelta(days=5))
    fixes = [
        PositionFix(now - timedelta(days=5, hours=-7, minutes=m), 3000.0, 10.0) for m in (5, 4)
    ]
    model.load_history([], fixes, replace=False)
    assert not model._gps_samples  # no routine absence left to sample from

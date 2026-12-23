"""A holiday (trip of days) neither changes the scores nor feeds the GPS calibration.

(The evidence clock that keeps a holiday from ageing the habits is tested in
``test_experts``; the v0.4 trip-clock patch is gone with the v0.4 prior.)
"""

from __future__ import annotations

from datetime import timedelta

from model_helpers import CONFIG, approach_fixes, away_input, drive_person, local

from hrp_core import PersonModel, PresenceTransition
from hrp_core.synthetic import DEFAULT_START, fixed_schedule_person, trip


def test_holiday_keeps_maturity_and_scores() -> None:
    base = fixed_schedule_person(days=84 + 14, seed=5)
    leave = local(DEFAULT_START, 0) + timedelta(days=63, hours=9)
    timeline = trip(base, leave, days=14)
    model = PersonModel(CONFIG)
    closes = drive_person(model, timeline)
    holiday = next(ep for ep, _ in closes if ep.kind == "t")
    assert holiday.duration > timedelta(days=13)
    before = [r for ep, r in closes if ep.returned_at < holiday.left_at][-1]
    at_return = next(r for ep, r in closes if ep == holiday)
    # The holiday is not scored and nothing aged: the maturity is unchanged.
    assert at_return == before
    index = int(holiday.left_at.timestamp())
    assert index not in {r.index for r in model.records()}


def _trip_input(minutes_into_absence: float):
    day = DEFAULT_START
    now_min = 9 * 60 + minutes_into_absence
    fixes = approach_fixes(local(day, now_min), 8_000.0, 40.0)
    return away_input(day, 9 * 60, now_min, fixes)


def test_no_calibration_on_trip() -> None:
    for hours, is_trip in ((2, False), (40, True)):
        model = PersonModel(CONFIG)
        model.observe_transition(PresenceTransition(local(DEFAULT_START, 9 * 60), False))
        inp = _trip_input(hours * 60)
        logged = model.observe_gps(inp, model.predict(inp))
        if is_trip:
            assert not model.gps.pending
            assert logged is False
        else:
            assert model.gps.pending  # positive control

"""A holiday (trip of days) neither ages the habits nor floods the prediction log."""

from __future__ import annotations

from datetime import timedelta

from model_helpers import CONFIG, local

from hrp_core import KernelBayesReturnModel
from hrp_core.prior import active_age_days, episode_keys, trip_seconds
from hrp_core.synthetic import fixed_schedule_person, replay_online, trip

DAY = 86400.0


def test_active_age_skips_trips() -> None:
    spans = [(10 * DAY, 24 * DAY)]  # a 14-day holiday
    assert active_age_days(0.0, 30 * DAY, spans) == 16.0
    assert active_age_days(25 * DAY, 30 * DAY, spans) == 5.0
    assert active_age_days(0.0, 30 * DAY) == 30.0
    assert trip_seconds(spans, 20 * DAY, 40 * DAY) == 4 * DAY


def test_episode_keys_shift_by_later_trips() -> None:
    timeline = trip(
        fixed_schedule_person(days=40, seed=3), local(fixed_schedule_person().start, 0) + timedelta(days=20), days=14
    )
    model = KernelBayesReturnModel(CONFIG)
    for _ in replay_online(model, timeline):
        pass
    trips = model.trips()
    assert trips, "the holiday is stored as a trip"
    holiday = trips[-1]
    keys = episode_keys(model.episodes(), CONFIG.timezone, trips)
    for ep, key in zip(model.episodes(), keys, strict=True):
        shift = key.left_ts - ep.left_at.timestamp()
        if ep.left_at < holiday.left_at:
            assert shift >= holiday.duration_minutes * 60.0 - 1.0
        else:
            assert shift == 0.0


def _maturity_around_holiday(holiday_days: float) -> tuple[float, float, KernelBayesReturnModel]:
    base = fixed_schedule_person(days=84 + int(holiday_days), seed=5)
    leave = local(base.start, 0) + timedelta(days=63, hours=9)
    timeline = trip(base, leave, days=holiday_days)
    model = KernelBayesReturnModel(CONFIG)
    before: list[float] = []
    for _ in replay_online(model, timeline, until=leave - timedelta(hours=1)):
        pass
    before.append(model.maturity(leave - timedelta(hours=1)).maturity)
    for _ in replay_online(model, timeline):
        pass
    holiday = model.trips()[-1]
    after = model.maturity(holiday.returned_at + timedelta(hours=1)).maturity
    return before[0], after, model


def test_holiday_keeps_maturity_and_log() -> None:
    before, after, model = _maturity_around_holiday(14)
    holiday = model.trips()[-1]
    assert holiday.duration_minutes > 13 * 1440
    # The holiday is not scored: no logged prediction falls inside it.
    log = model._log.resolved  # noqa: SLF001
    assert log
    assert not [e for e in log if holiday.left_at <= e.ts <= holiday.returned_at]
    # ...and the habits did not get two weeks older.
    assert after >= 0.9 * before

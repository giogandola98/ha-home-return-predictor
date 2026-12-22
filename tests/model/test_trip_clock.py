"""A holiday (trip of days) neither ages the habits nor floods the prediction log."""

from __future__ import annotations

from datetime import datetime, timedelta

from model_helpers import CONFIG, approach_fixes, away_input, local

from hrp_core import KernelBayesReturnModel, ModelConfig, PresenceTransition
from hrp_core.prior import active_age_days, episode_keys, trip_seconds
from hrp_core.synthetic import DEFAULT_START, fixed_schedule_person, replay_online, trip

DAY = 86400.0


def test_active_age_skips_trips() -> None:
    spans = [(10 * DAY, 24 * DAY)]  # a 14-day holiday
    assert active_age_days(0.0, 30 * DAY, spans) == 16.0
    assert active_age_days(25 * DAY, 30 * DAY, spans) == 5.0
    assert active_age_days(0.0, 30 * DAY) == 30.0
    assert trip_seconds(spans, 20 * DAY, 40 * DAY) == 4 * DAY


def test_episode_keys_shift_by_later_trips() -> None:
    start = local(DEFAULT_START, 0) + timedelta(days=20)
    timeline = trip(fixed_schedule_person(days=40, seed=3), start, days=14)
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
    leave = local(DEFAULT_START, 0) + timedelta(days=63, hours=9)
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


def test_prune_ignores_trip_time() -> None:
    cfg = ModelConfig(timezone=CONFIG.timezone, half_life_days=2.0)  # retention: 20 days
    base = fixed_schedule_person(days=15, seed=7)
    leave = local(DEFAULT_START, 0) + timedelta(days=15)
    early = local(DEFAULT_START, 0) + timedelta(days=3)

    def first_episode(timeline) -> datetime:
        model = KernelBayesReturnModel(cfg)
        for _ in replay_online(model, timeline):
            pass
        return min(e.left_at for e in model.episodes())

    # 30 days of holiday would age the first week past the 20-day retention on the
    # calendar clock; on the habit clock they are ~15 days old.
    assert first_episode(trip(base, leave, days=30)) < early
    # Control: the same 30 days spent at home (no trip) do prune them.
    control = ModelConfig(timezone=CONFIG.timezone, half_life_days=2.0)
    model = KernelBayesReturnModel(control)
    for _ in replay_online(model, base):
        pass
    assert model.episodes()
    model._prune(leave + timedelta(days=30))  # noqa: SLF001
    assert not model.episodes()


def _trip_input(minutes_into_absence: float):
    day = DEFAULT_START
    now_min = 9 * 60 + minutes_into_absence
    fixes = approach_fixes(local(day, now_min), 8_000.0, 40.0)
    return away_input(day, 9 * 60, now_min, fixes)


def test_no_calibration_on_trip() -> None:
    for hours, is_trip in ((2, False), (40, True)):
        model = KernelBayesReturnModel(CONFIG)
        model.observe_transition(PresenceTransition(local(DEFAULT_START, 9 * 60), False))
        inp = _trip_input(hours * 60)
        before = list(model._log.pending)  # noqa: SLF001
        logged = model.log_prediction(inp, model.predict(inp))
        if is_trip:
            assert not model._calib_pending  # noqa: SLF001
            assert logged is False
            assert model._log.pending == before  # noqa: SLF001
        else:
            assert model._calib_pending  # noqa: SLF001 - positive control

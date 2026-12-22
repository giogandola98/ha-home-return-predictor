"""A holiday (trip of days) neither ages the habits nor changes the scores."""

from __future__ import annotations

from datetime import datetime, timedelta

from model_helpers import CONFIG, approach_fixes, away_input, drive_person, local

from hrp_core import KernelBayesReturnModel, ModelConfig, PersonModel, PresenceTransition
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
        logged = model.observe_gps(inp, model.predict(inp))
        if is_trip:
            assert not model._calib_pending  # noqa: SLF001
            assert logged is False
        else:
            assert model._calib_pending  # noqa: SLF001 - positive control

"""A return that is physically impossible within the horizon must not be predicted.

Regression: a person standing still ~1100 km from home at their usual return time got
P(return within 90 min) = 0.36 and an ETA a couple of hours away, because without movement
the GPS likelihood ratio is neutral and the distance itself was never used.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from model_helpers import CONFIG, away_input, local, next_weekday

from hrp_core import PersonModel, PositionFix
from hrp_core.evidence import MAX_TRAVEL_SPEED_KMH, P_MAX, P_MIN, min_travel_minutes
from hrp_core.gps_calibration import posterior
from hrp_core.survival import apply_evidence
from hrp_core.synthetic import DEFAULT_START, fixed_schedule_person, replay_online

FAR_M = 1_102_970.0  # the real case: ~1103 km from home


def stationary_fixes(now: datetime, distance_m: float, minutes: float = 10.0) -> list[PositionFix]:
    """Fresh, accurate fixes of someone who is not moving."""
    return [
        PositionFix(now - timedelta(minutes=t), distance_m, 15.0)
        for t in (minutes, minutes * 0.66, minutes * 0.33, 0.0)
    ]


@pytest.fixture(scope="module")
def trained() -> PersonModel:
    tl = fixed_schedule_person(days=56, seed=7)
    model = PersonModel(CONFIG)
    for _ in replay_online(model, tl):
        pass
    return model


def test_min_travel_minutes() -> None:
    assert min_travel_minutes(None) is None
    assert min_travel_minutes(0.0) == 0.0
    assert min_travel_minutes(FAR_M) == pytest.approx(FAR_M / 1000 / MAX_TRAVEL_SPEED_KMH * 60)


def test_far_away_at_usual_return_time_is_not_returning(trained: PersonModel) -> None:
    day = next_weekday(DEFAULT_START + timedelta(days=57), 1)
    now = local(day, 17 * 60 + 15)  # the synthetic person's usual return time
    near = trained.predict(away_input(day, 465, 17 * 60 + 15, stationary_fixes(now, 3_000.0)))
    far = trained.predict(away_input(day, 465, 17 * 60 + 15, stationary_fixes(now, FAR_M)))

    assert near.probability > 0.5  # habit says: coming home now
    assert far.probability == 0.0  # but 1100 km cannot be covered in 90 minutes (F(H) = 0)
    assert far.eta is not None
    assert (far.eta - now).total_seconds() / 60 >= min_travel_minutes(FAR_M) - 1e-6
    assert far.reason["feasible"] is False
    assert far.reason["min_travel_minutes"] == pytest.approx(min_travel_minutes(FAR_M), abs=0.1)
    assert near.reason["feasible"] is True


def test_elapsed_time_since_fix_is_credited(trained: PersonModel) -> None:
    day = next_weekday(DEFAULT_START + timedelta(days=57), 1)
    now = local(day, 17 * 60 + 15)
    base = away_input(day, 465, 17 * 60 + 15)
    minimum = min_travel_minutes(FAR_M)
    # fix 60 min old: still far beyond the horizon
    old = PositionFix(now - timedelta(minutes=60), FAR_M, 15.0)
    assert trained.predict(replace(base, last_fix=old)).probability == 0.0
    # fix old enough that the person could be almost home by now: no cap
    older = PositionFix(now - timedelta(minutes=minimum - 30), FAR_M, 15.0)
    pred = trained.predict(replace(base, last_fix=older))
    assert pred.reason["feasible"] is True and pred.probability > 0.0
    # 30 min still to cover: the habit, with the "silent" evidence of the quiet phone,
    # truncated at 30 min
    h = CONFIG.horizon_minutes
    habit = trained.predict(base).distribution
    assert pred.evidence_key == "silent_far"
    pi = min(max(posterior(habit.cdf(h), trained.gps.cells["silent_far"]), P_MIN), P_MAX)
    expected = apply_evidence(habit, horizon_minutes=h, pi=pi).truncate(30.0)
    assert pred.distribution.values == pytest.approx(expected.values, abs=1e-9)
    assert pred.probability == pytest.approx(expected.cdf(h), abs=1e-9)
    assert pred.distribution.cdf(30.0) == 0.0
    assert pred.reason["min_travel_minutes"] == pytest.approx(30.0, abs=0.1)


def test_stale_last_fix_still_caps_when_phone_is_quiet(trained: PersonModel) -> None:
    """A stationary phone may not report for >30 min: the fresh-fix window is empty."""
    day = next_weekday(DEFAULT_START + timedelta(days=57), 1)
    now = local(day, 17 * 60 + 15)
    base = away_input(day, 465, 17 * 60 + 15)  # no fresh fixes at all
    far_old = PositionFix(now - timedelta(minutes=60), FAR_M, 15.0)
    pred = trained.predict(replace(base, last_fix=far_old))
    assert pred.probability == 0.0
    assert pred.reason["feasible"] is False
    expected = min_travel_minutes(FAR_M) - 60
    assert pred.reason["min_travel_minutes"] == pytest.approx(expected, abs=0.1)
    # without any position information the habit model is left untouched
    assert trained.predict(base).probability > 0.5

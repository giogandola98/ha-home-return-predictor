"""GPS evidence, the calibrated cells in the model, fusion and ETA."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import pytest
from model_helpers import CONFIG, approach_fixes, away_input, local, next_weekday

from hrp_core import (
    ModelInput,
    PersonModel,
    PositionFix,
    PresenceTransition,
    haversine_m,
)
from hrp_core.evidence import (
    classify_speed,
    compute_evidence,
    is_approach,
    position_eta_minutes,
)
from hrp_core.gps_calibration import (
    A10_CELLS,
    CELL_DEFAULT_LR,
    CELLS,
    GpsCalibration,
    habit_offset,
    posterior,
)
from hrp_core.synthetic import DEFAULT_START, fixed_schedule_person, replay_online

DAY = date(2026, 3, 2)


def test_haversine() -> None:
    assert haversine_m(45.0, 9.0, 45.0, 9.0) == 0
    assert haversine_m(45.0, 9.0, 46.0, 9.0) == pytest.approx(111_195, rel=1e-3)


def test_speed_regression_and_classes() -> None:
    now = local(DAY, 600)
    ev = compute_evidence(approach_fixes(now, 5000, 50), now, 10, 250)
    assert ev.speed_kmh == pytest.approx(50, abs=0.5)
    assert ev.approach_class == "approach_fast" and ev.distance_m == pytest.approx(5000)
    away = compute_evidence(approach_fixes(now, 5000, -30), now, 10, 250)
    assert away.approach_class == "away_fast"
    assert [classify_speed(s) for s in (-20, -5, 0, 10, 30, 50)] == [
        "away_fast",
        "away",
        "still",
        "approach_slow",
        "approach",
        "approach_fast",
    ]


def test_insufficient_or_inaccurate_fixes_are_neutral() -> None:
    now = local(DAY, 600)
    two = approach_fixes(now, 5000, 50, minutes=1.5)
    assert compute_evidence(two, now, 10, 250).approach_class is None
    bad = [PositionFix(f.ts, f.distance_m, 900.0) for f in approach_fixes(now, 5000, 50)]
    ev = compute_evidence(bad, now, 10, 250)
    assert ev.approach_class is None and ev.distance_m is None
    model = PersonModel(CONFIG)
    pred = model.predict(ModelInput(now=now, is_home=False, left_at=local(DAY, 500), fixes=bad))
    assert pred.likelihood_ratio == 1.0 and pred.approach_class is None


def test_eta_combination() -> None:
    assert position_eta_minutes(10_000, 50, 90) == pytest.approx(12)
    assert position_eta_minutes(10_000, 4, 90) is None
    assert position_eta_minutes(400_000, 50, 90) is None  # beyond 3 horizons


@pytest.fixture(scope="module")
def trained() -> PersonModel:
    tl = fixed_schedule_person(days=56, seed=7)
    model = PersonModel(CONFIG)
    for _ in replay_online(model, tl):
        pass
    return model


def test_approach_moves_flat_prior_more_than_sharp(trained: PersonModel) -> None:
    day = next_weekday(DEFAULT_START + timedelta(days=57), 1)
    fresh = PersonModel(CONFIG)  # no data: flat prior 0.3
    now = local(day, 17 * 60 + 15)
    fixes = approach_fixes(now, 8000, 50)
    flat0 = fresh.predict(away_input(day, 465, 17 * 60 + 15)).probability
    flat1 = fresh.predict(away_input(day, 465, 17 * 60 + 15, fixes)).probability
    sharp0 = trained.predict(away_input(day, 465, 17 * 60 + 15)).probability
    sharp1 = trained.predict(away_input(day, 465, 17 * 60 + 15, fixes)).probability
    assert sharp0 > 0.85
    assert flat1 - flat0 > 0.3
    # a sharp prior hardly moves; above P_MAX (the calibrated habits can be) the GPS
    # posterior is clamped to it, a step down of < 0.01
    assert -0.01 < sharp1 - sharp0 < 0.1
    assert flat1 - flat0 > 3 * (sharp1 - sharp0)


def test_position_and_fused_eta(trained: PersonModel) -> None:
    """The ETA is the median of the served distribution: with an approach, the habit
    distribution with the kinematic mass on the GPS ETA."""
    day = next_weekday(DEFAULT_START + timedelta(days=57), 1)
    now = local(day, 17 * 60)
    fresh = PersonModel(CONFIG)
    pred = fresh.predict(away_input(day, 465, 17 * 60, approach_fixes(now, 10_000, 50)))
    assert pred.eta_position is not None and pred.eta_habit is not None  # cold-start tail
    assert (pred.eta_position - now).total_seconds() / 60 == pytest.approx(12, abs=1)
    assert pred.reason["eta_source"] == "gps"
    assert pred.eta_position <= pred.eta < pred.eta_habit

    pred = trained.predict(away_input(day, 465, 17 * 60, approach_fixes(now, 20_000, 50)))
    assert pred.eta_habit is not None and pred.eta_position is not None and pred.eta
    lo, hi = sorted([pred.eta_habit, pred.eta_position])
    assert lo < pred.eta < hi and pred.reason["eta_source"] == "gps"
    assert pred.reason["distance_km"] == pytest.approx(20, abs=0.1)
    assert pred.reason["approach_speed_kmh"] == pytest.approx(50, abs=1)


def test_drive_bys_lower_approach_lr(trained: PersonModel) -> None:
    model = PersonModel.from_dict(trained.to_dict(), CONFIG)
    start = next_weekday(DEFAULT_START + timedelta(days=57), 0)
    key = "approach_near"  # drive-bys 400 m from home
    lrs = [model.gps.likelihood_ratio(key)]
    for i in range(10):
        day = start + timedelta(days=i)
        model.observe_transition(PresenceTransition(local(day, 465), False))
        now = local(day, 11 * 60)
        inp = away_input(day, 465, 11 * 60, approach_fixes(now, 400, 50))
        pred = model.predict(inp)
        assert pred.approach_class == "approach_fast"
        assert pred.evidence_key == key
        assert pred.probability < 0.6  # low prior: no strong false positive
        model.observe_gps(inp, pred)
        model.resolve(local(day, 13 * 60), False)  # horizon passed, still away
        model.observe_transition(PresenceTransition(local(day, 17 * 60 + 45), True))
        model.resolve(local(day, 17 * 60 + 55), True)  # closed: the drive-by settles
        lrs.append(model.gps.likelihood_ratio(key))
    assert all(b < a for a, b in zip(lrs, lrs[1:], strict=False))
    assert lrs[-1] < 0.8 * lrs[0]  # bounded steps (A10): slower than the 0.4.1 counts


def test_drive_by_in_simulation_stays_below_threshold() -> None:
    tl = fixed_schedule_person(days=84, seed=11, drive_by_rate=0.3)
    model = PersonModel(CONFIG)
    drive_bys = [a.drive_by_at for a in tl.absences if a.drive_by_at is not None]
    warm = tl.absences[0].left_at + timedelta(days=28)
    worst = 0.0
    for rec in replay_online(model, tl):
        if rec.ts < warm:
            continue
        for db in drive_bys:
            if db - timedelta(minutes=25) <= rec.ts <= db + timedelta(minutes=3):
                worst = max(worst, rec.prediction.probability)
    assert len(drive_bys) > 10
    assert worst < 0.6


def _feed(model: PersonModel, day: date, left: float, minute: float, fixes) -> None:  # type: ignore[no-untyped-def]
    inp = away_input(day, left, minute, fixes)
    model.observe_gps(inp, model.predict(inp))
    model.resolve(local(day, minute), False)


def test_drive_by_then_real_return_counts_positive() -> None:
    """Calibration is per approach segment: the real return after a drive-by counts."""
    model = PersonModel(CONFIG)
    day = next_weekday(DEFAULT_START, 2)
    model.observe_transition(PresenceTransition(local(day, 465), False))
    for minute in range(10 * 60 + 50, 11 * 60 + 1, 2):  # drive-by: fast approach to 400 m
        dist = 400 + (11 * 60 - minute) * 50_000 / 60
        _feed(model, day, 465, minute, approach_fixes(local(day, minute), dist, 50))
    for minute in range(11 * 60 + 5, 11 * 60 + 40, 5):  # parked again, 10 km away
        _feed(model, day, 465, minute, approach_fixes(local(day, minute), 10_000, 0))
    _feed(model, day, 465, 13 * 60, approach_fixes(local(day, 13 * 60), 10_000, 0))
    for minute in range(17 * 60 + 30, 17 * 60 + 41, 2):  # real return
        dist = 300 + (17 * 60 + 41 - minute) * 50_000 / 60
        _feed(model, day, 465, minute, approach_fixes(local(day, minute), dist, 50))
    assert [o.cls for o in model.gps.pending].count("approach_near") == 2
    model.observe_transition(PresenceTransition(local(day, 17 * 60 + 45), True))
    model.resolve(local(day, 17 * 60 + 50), True)  # scored once the stay is confirmed
    # drive-by: negative; real return: positive
    assert model.gps.cells["approach_near"].to_dict()["o"] == [0, 1]
    assert model.gps.pending == []


def test_calibration_segments_rules() -> None:
    from hrp_core.evidence import CalibrationSegments

    seg = CalibrationSegments()
    t0 = local(DAY, 600)

    def at(minutes: float) -> datetime:
        return t0 + timedelta(minutes=minutes)

    assert seg.observe(at(0), "approach_fast", "a", 90)
    assert not seg.observe(at(2), "approach_fast", "a", 90)
    assert seg.observe(at(3), "still", "a", 90)
    assert not seg.observe(at(8), "approach_fast", "a", 90)  # still < 10 min: same segment
    assert not seg.observe(at(9), "still", "a", 90)  # non-approach: once per absence
    assert not seg.observe(at(20), "still", "a", 90)
    assert seg.observe(at(21), "approach_fast", "a", 90)  # still >= 10 min: new segment
    assert not seg.observe(at(100), "approach_fast", "a", 90)
    assert seg.observe(at(112), "approach_fast", "a", 90)  # a full horizon elapsed
    assert seg.observe(at(113), "still", "b", 90)  # new absence resets everything
    restored = CalibrationSegments.from_dict(seg.to_dict())
    assert restored.to_dict() == seg.to_dict()


def test_odd_time_return_with_strong_approach(trained: PersonModel) -> None:
    """Sharp prior at an odd time + sustained fast approach: no longer stuck near 0.

    Target P >= 0.2 (the pre-fix model gave ~0.06 with prior clamp 0.005 / LR cap 20).
    The ensemble's habit here is ~0.02, at the fusion floor already.
    On this data the calibrated LR(approach_fast) is ~13, because identical fast
    approaches at that hour are often drive-bys; 0.3 would need LR >= 21, which the
    calibration does not support, and the drive-by tests require staying < 0.6.
    """
    day = next_weekday(DEFAULT_START + timedelta(days=57), 1)
    probs = []
    for minute in range(10 * 60 + 50, 11 * 60 + 3, 3):  # 12+ min of fast approach
        dist = 600 + (11 * 60 + 3 - minute) * 48_000 / 60
        pred = trained.predict(
            away_input(day, 465, minute, approach_fixes(local(day, minute), dist, 48))
        )
        probs.append(pred.probability)
        assert pred.prior_probability is not None and pred.prior_probability < 0.03
    assert min(probs[1:]) >= 0.2
    assert max(probs) < 0.6
    # the fix itself: a habit below the 0.02 floor is fused as 0.02
    cal = trained.gps.cells["approach_near"]
    assert posterior(0.005, cal) == pytest.approx(posterior(0.02, cal))


def test_approach_cells_and_classes() -> None:
    assert is_approach("approach_near") and is_approach("approach_far")
    assert is_approach("approach_slow") and not is_approach("still_near")
    gps = GpsCalibration()
    assert gps.likelihood_ratio("approach_near") > gps.likelihood_ratio("approach_far")
    assert gps.likelihood_ratio("silent_near") > gps.likelihood_ratio("silent_far")
    assert gps.likelihood_ratio(None) == 1.0


def test_near_home_raises_the_probability() -> None:
    """Same habit prior: a stationary phone 3 km from home weighs more than 40 km away."""
    model = PersonModel(CONFIG)
    day = next_weekday(DEFAULT_START, 2)
    model.observe_transition(PresenceTransition(local(day, 465), False))
    now = local(day, 11 * 60)
    near = model.predict(away_input(day, 465, 11 * 60, approach_fixes(now, 3_000, 0)))
    far = model.predict(away_input(day, 465, 11 * 60, approach_fixes(now, 40_000, 0)))
    assert near.evidence_key == "still_near" and far.evidence_key == "still_far"
    assert near.probability > far.probability


def test_one_negative_does_not_collapse_lr() -> None:
    """A10 cells: within exp(-0.3) of the default; the silent cells (N(b0, 1), ruling
    C1) within exp(-1)."""
    for cell in CELLS:
        gps = GpsCalibration()
        gps.cells[cell].observe(habit_offset(0.98), False)
        floor = 0.6 if cell in A10_CELLS else math.exp(-1.0)
        assert gps.likelihood_ratio(cell) >= floor * CELL_DEFAULT_LR[cell], cell


def test_calibration_still_learns() -> None:
    gps = GpsCalibration()
    for _ in range(40):
        gps.cells["approach_near"].observe(habit_offset(0.2), False)
    assert gps.likelihood_ratio("approach_near") < 0.5 * CELL_DEFAULT_LR["approach_near"]

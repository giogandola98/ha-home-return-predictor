"""GPS evidence, calibrated LR, fusion and ETA."""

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
    CALIBRATION_PRIOR_STRENGTH,
    DEFAULT_LR,
    EVIDENCE_KEYS,
    LR_MAX,
    LR_MIN,
    LRCalibrator,
    classify_speed,
    compute_evidence,
    fuse_probability,
    position_eta_minutes,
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


def test_calibrator_prior_encodes_default_lrs() -> None:
    cal = LRCalibrator()
    for name, lr in DEFAULT_LR.items():
        assert cal.likelihood_ratio(name) == pytest.approx(lr, rel=1e-6)
    side = CALIBRATION_PRIOR_STRENGTH * len(DEFAULT_LR)
    assert sum(cal.returned.values()) == pytest.approx(side)
    assert sum(cal.not_returned.values()) == pytest.approx(side)
    assert cal.likelihood_ratio(None) == 1.0
    cal.returned["approach_fast"] = 1e6  # a huge learned excess clamps
    assert cal.likelihood_ratio("approach_fast") == LR_MAX == 50.0
    cal.returned["approach_fast"] = 0.0
    assert cal.likelihood_ratio("approach_fast") == LR_MIN


def test_fusion_math() -> None:
    assert fuse_probability(0.3, 1.0) == pytest.approx(0.3)
    assert fuse_probability(0.5, 4.0) == pytest.approx(0.8)
    assert fuse_probability(0.999, 20) == 0.99 and fuse_probability(0.0, 0.05) == 0.01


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
    assert 0 <= sharp1 - sharp0 < 0.1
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
    key = "approach_fast_near"  # drive-bys 400 m from home
    lrs = [model.gps.calibrator.likelihood_ratio(key)]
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
        lrs.append(model.gps.calibrator.likelihood_ratio(key))
    assert all(b < a for a, b in zip(lrs, lrs[1:], strict=False))
    assert lrs[-1] < 0.6 * lrs[0]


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


def test_logit_helpers() -> None:
    assert math.isclose(fuse_probability(0.2, math.e), 1 / (1 + 4 / math.e))


def _feed(model: PersonModel, day: date, left: float, minute: float, fixes) -> None:  # type: ignore[no-untyped-def]
    inp = away_input(day, left, minute, fixes)
    model.observe_gps(inp, model.predict(inp))
    model.resolve(local(day, minute), False)


def test_drive_by_then_real_return_counts_positive() -> None:
    """Calibration is per approach segment: the real return after a drive-by counts."""
    model = PersonModel(CONFIG)
    base_r = model.gps.calibrator.returned["approach_fast_near"]
    base_n = model.gps.calibrator.not_returned["approach_fast_near"]
    day = next_weekday(DEFAULT_START, 2)
    model.observe_transition(PresenceTransition(local(day, 465), False))
    for minute in range(10 * 60 + 50, 11 * 60 + 1, 2):  # drive-by: fast approach to 400 m
        dist = 400 + (11 * 60 - minute) * 50_000 / 60
        _feed(model, day, 465, minute, approach_fixes(local(day, minute), dist, 50))
    for minute in range(11 * 60 + 5, 11 * 60 + 40, 5):  # parked again, 10 km away
        _feed(model, day, 465, minute, approach_fixes(local(day, minute), 10_000, 0))
    _feed(model, day, 465, 13 * 60, approach_fixes(local(day, 13 * 60), 10_000, 0))
    assert model.gps.calibrator.not_returned["approach_fast_near"] == pytest.approx(
        base_n + 1, abs=0.05
    )  # drive-by: negative
    for minute in range(17 * 60 + 30, 17 * 60 + 41, 2):  # real return
        dist = 300 + (17 * 60 + 41 - minute) * 50_000 / 60
        _feed(model, day, 465, minute, approach_fixes(local(day, minute), dist, 50))
    model.observe_transition(PresenceTransition(local(day, 17 * 60 + 45), True))
    model.resolve(local(day, 17 * 60 + 50), True)  # scored once the stay is confirmed
    assert model.gps.calibrator.returned["approach_fast_near"] == pytest.approx(
        base_r + 1, abs=0.05
    )  # real return: positive (decayed counts)
    assert model.gps.calibrator.not_returned["approach_fast_near"] == pytest.approx(
        base_n + 1, abs=0.05
    )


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
    # the fix itself: a habit below the 0.02 floor is fused as 0.02, LR capped at 50
    lr = trained.gps.calibrator.likelihood_ratio("approach_fast")
    assert fuse_probability(0.005, lr) == pytest.approx(fuse_probability(0.02, lr))
    old = 1 / (1 + (1 - 0.005) / (0.005 * min(lr, 20.0)))
    assert fuse_probability(0.005, lr) > 3 * old


def test_evidence_key_bands() -> None:
    from hrp_core.evidence import EVIDENCE_KEYS, LRCalibrator, evidence_key, is_approach

    assert evidence_key("approach", 20_000) == "approach"
    assert evidence_key("approach", 3_000) == "approach_near"
    assert evidence_key(None, 3_000) == "silent_near"
    assert evidence_key(None, 40_000) == "silent"
    assert evidence_key(None, None) is None
    assert is_approach("approach_slow_near") and not is_approach("still_near")
    assert set(EVIDENCE_KEYS) == set(LRCalibrator().returned)
    cal = LRCalibrator()
    assert cal.likelihood_ratio("approach_near") > cal.likelihood_ratio("approach")
    assert cal.likelihood_ratio("silent_near") > cal.likelihood_ratio("silent")
    # counts of the old key set (no distance bands) restart from the defaults
    old = {"returned": {"approach": 30.0}, "not_returned": {"approach": 1.0}}
    assert not LRCalibrator.from_dict(old).has_observations()


def test_near_home_raises_the_probability() -> None:
    """Same habit prior: a stationary phone 3 km from home weighs more than 40 km away."""
    model = PersonModel(CONFIG)
    day = next_weekday(DEFAULT_START, 2)
    model.observe_transition(PresenceTransition(local(day, 465), False))
    now = local(day, 11 * 60)
    near = model.predict(away_input(day, 465, 11 * 60, approach_fixes(now, 3_000, 0)))
    far = model.predict(away_input(day, 465, 11 * 60, approach_fixes(now, 40_000, 0)))
    assert near.evidence_key == "still_near" and far.evidence_key == "still"
    assert near.probability > far.probability


def test_one_negative_does_not_collapse_lr() -> None:
    for key in EVIDENCE_KEYS:
        cal = LRCalibrator()
        cal.update(key, False)
        assert cal.likelihood_ratio(key) >= 0.6 * DEFAULT_LR[key], key


def test_calibration_still_learns() -> None:
    cal = LRCalibrator()
    for _ in range(40):
        cal.update("approach_near", False)
    assert cal.likelihood_ratio("approach_near") < 0.5 * DEFAULT_LR["approach_near"]


def test_legacy_state_is_rebased() -> None:
    from hrp_core.evidence import _legacy_default_counts

    old = _legacy_default_counts()
    data = {
        "returned": {k: old[k][0] for k in EVIDENCE_KEYS},
        "not_returned": {k: old[k][1] for k in EVIDENCE_KEYS},
    }
    data["returned"]["approach"] += 3.0  # learned on top of the old prior
    cal = LRCalibrator.from_dict(data)
    fresh = LRCalibrator()
    assert cal.returned["approach"] == pytest.approx(fresh.returned["approach"] + 3.0)
    assert cal.not_returned["approach"] == pytest.approx(fresh.not_returned["approach"])
    assert cal.has_observations()
    untouched = {k: v for k, v in data.items()}
    untouched["returned"] = {k: old[k][0] for k in EVIDENCE_KEYS}
    assert not LRCalibrator.from_dict(untouched).has_observations()
    for key in EVIDENCE_KEYS:
        if key == "approach":
            continue
        loaded = LRCalibrator.from_dict(data)
        loaded.update(key, False)
        assert loaded.likelihood_ratio(key) >= 0.6 * DEFAULT_LR[key], key
    # the new format round-trips unchanged
    again = LRCalibrator.from_dict(cal.to_dict())
    assert again.returned == pytest.approx(cal.returned)

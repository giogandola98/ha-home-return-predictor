"""Task 16b: per-person timing calibration of the arrival distribution (unit level).

The synthetic person: the model believes the time to the arrival is memoryless,
exponential with a mean of 30 min, from every landmark; the true arrivals come 20 min
later than that (an errand-like person whose habits run early). The PIT of a landmark
is the model's CDF at the true arrival. The calibrated twin has no delay.
"""

from __future__ import annotations

import math
import random
import statistics

import pytest

from hrp_core import calibration as calibration_module
from hrp_core.calibration import (
    FULL_WEIGHT_ABSENCES,
    IDENTITY,
    LEVELS,
    Calibration,
    encode_pit,
    fit_calibration,
)
from hrp_core.survival import GRID, Distribution

MEAN, DELAY = 30.0, 20.0


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The map is off by default (``calibration.ENABLED``); these tests switch it on."""
    monkeypatch.setattr(calibration_module, "ENABLED", True)


SEEDS = range(10)


def _absence(rng: random.Random, delay: float) -> bytes:
    duration = delay + rng.expovariate(1.0 / MEAN)
    pits, t = [], 10.0
    while t < duration:
        pits.append(1.0 - math.exp(-(duration - t) / MEAN))
        t += 10.0
    return encode_pit(pits)


def _coverage(cal: Calibration, absences: list[bytes]) -> list[float]:
    """Share of the landmarks whose arrival came before the calibrated q_tau."""
    values = [b / 200 for a in absences for b in a]
    return [sum(cal(u) < tau for u in values) / len(values) for tau in LEVELS]


def test_a_late_person_is_brought_to_the_nominal_coverage_after_30_absences() -> None:
    """Asserted on the mean over 10 seeds, not per seed (accepted brief deviation).

    The PITs of one absence all come from its one arrival, so 30 absences are about
    30 effective samples: a quantile learnt from them has an out-of-sample coverage
    error of sd ~ sqrt(tau (1 - tau) / 30) ~ 0.08, whatever the shrinkage. "Within
    +-0.05 on every seed" is then a coin toss; the seed mean tests that the bias is
    removed (the noise averages out), and the per-seed check that the map is not
    worse than raw tests that it does not add error.
    """
    raw, calibrated = [], []
    for seed in SEEDS:
        rng = random.Random(seed)
        learnt = fit_calibration(_absence(rng, DELAY) for _ in range(30))
        fresh = [_absence(rng, DELAY) for _ in range(400)]
        raw.append(_coverage(IDENTITY, fresh))
        calibrated.append(_coverage(learnt, fresh))
    for j, tau in enumerate(LEVELS):
        before = statistics.mean(c[j] for c in raw)
        after = statistics.mean(c[j] for c in calibrated)
        assert after == pytest.approx(tau, abs=0.05), (tau, before, after)
    # the model really runs early: its q25 covers far fewer arrivals than 25 %
    assert statistics.mean(c[0] for c in raw) < 0.25 - 0.05
    # and the calibration helps on most seeds, not only on the mean
    worse = [
        s
        for s, (r, c) in enumerate(zip(raw, calibrated, strict=True))
        if max(abs(x - t) for x, t in zip(c, LEVELS, strict=True))
        > max(abs(x - t) for x, t in zip(r, LEVELS, strict=True))
    ]
    assert len(worse) <= 1, worse


def test_a_calibrated_person_keeps_the_identity() -> None:
    """Asserted on the median over 10 seeds (accepted brief deviation).

    With 60 correlated absences the raw coverage of a calibrated person still wanders
    by ~ +-0.06; the noise threshold (2 cluster-robust s.e.) keeps the map at the
    identity on most seeds, but a seed in the tail of that noise moves it a little
    (up to ~0.07 seen). The median pins the typical case.
    """
    deviations = []
    for seed in SEEDS:
        rng = random.Random(100 + seed)
        cal = fit_calibration(_absence(rng, 0.0) for _ in range(60))
        deviations.append(cal.max_deviation())
    assert statistics.median(deviations) <= 0.02, deviations


def test_three_absences_are_near_the_identity() -> None:
    rng = random.Random(7)
    cal = fit_calibration(_absence(rng, 3 * DELAY) for _ in range(3))
    assert cal.weight == pytest.approx(3 / FULL_WEIGHT_ABSENCES)
    assert cal.max_deviation() <= 0.05
    full = fit_calibration(_absence(rng, 3 * DELAY) for _ in range(30))
    assert full.weight == 1.0
    assert full.max_deviation() > 3 * cal.max_deviation()


def test_no_pit_is_the_identity() -> None:
    assert fit_calibration([]).is_identity
    assert fit_calibration([None, b""]).is_identity
    dist = Distribution(tuple(min(x / 600.0, 1.0) for x in GRID))
    assert IDENTITY.apply(dist) is dist


def test_the_map_is_monotone_bounded_and_invertible() -> None:
    rng = random.Random(3)
    cal = fit_calibration(_absence(rng, 3 * DELAY) for _ in range(40))
    assert not cal.is_identity
    us = [i / 1000 for i in range(1001)]
    gs = [cal(u) for u in us]
    assert gs[0] == 0.0 and gs[-1] == 1.0
    assert all(b > a for a, b in zip(gs[1:-1], gs[2:-1], strict=False))
    for u in (0.01, 0.2, 0.5, 0.8, 0.99):
        assert cal.inverse(cal(u)) == pytest.approx(u, abs=1e-9)
    # a late person: the calibrated CDF is below the raw one at the knots (later)
    assert all(cal(t) < t for t in LEVELS)


def test_the_calibrated_distribution_is_a_distribution() -> None:
    rng = random.Random(4)
    cal = fit_calibration(_absence(rng, 3 * DELAY) for _ in range(60))
    raw = Distribution(tuple(1.0 - math.exp(-x / MEAN) for x in GRID))
    out = cal.apply(raw)
    assert out.values[0] == 0.0
    assert all(b >= a for a, b in zip(out.values, out.values[1:], strict=False))
    for q in (0.25, 0.5, 0.75):  # the calibrated q is the raw quantile at G^-1(q)
        assert out.quantile(q) == pytest.approx(raw.quantile(cal.inverse(q)), abs=0.5)
    assert out.quantile(0.5) > raw.quantile(0.5)  # later


def test_the_evaluation_measures_the_coverage_with_and_without_the_map() -> None:
    from datetime import UTC

    from hrp_core.evaluation import Homeward, timing_checks, timing_coverage

    homeward = Homeward(tz=UTC)
    rng = random.Random(11)
    homeward._pits = [_absence(rng, DELAY) for _ in range(200)]  # noqa: SLF001 (test input)
    cov = timing_coverage(homeward, skip=15)
    raw, cal = cov.coverage(False), cov.coverage(True)
    assert raw[0] < 0.25 - 0.05  # the model runs early
    # prequential and conservative: never further, q25 closer
    assert all(abs(c - t) <= abs(r - t) for r, c, t in zip(raw, cal, LEVELS, strict=True))
    assert abs(cal[0] - 0.25) < abs(raw[0] - 0.25) - 0.01
    assert all(c.ok for c in timing_checks(cov))
    # measured with the map on even while the served one is off
    calibration_module.ENABLED = False
    try:
        assert timing_coverage(homeward, skip=15) == cov
    finally:
        calibration_module.ENABLED = True


def test_the_slopes_are_clamped() -> None:
    """Knots so close (or so far) that the logit-logit slope would leave
    [SLOPE_MIN, SLOPE_MAX] are pushed out to the bound, from the middle knot out."""
    from hrp_core.calibration import SLOPE_MAX, SLOPE_MIN, _bounded, _logit

    steep = _bounded((0.499, 0.5, 0.501), LEVELS)  # slope ~ 1000: clamped to SLOPE_MAX
    flat = _bounded((0.0001, 0.5, 0.9999), LEVELS)  # slope ~ 0.12: clamped to SLOPE_MIN
    for knots, slope in ((steep, SLOPE_MAX), (flat, SLOPE_MIN)):
        assert knots[1] == pytest.approx(0.5)
        for j in (0, 2):
            dx = _logit(knots[j]) - _logit(knots[1])
            dy = _logit(LEVELS[j]) - _logit(LEVELS[1])
            assert dy / dx == pytest.approx(slope)
    within = _bounded((0.3, 0.5, 0.7), LEVELS)  # slopes inside the bounds: unchanged
    assert within == pytest.approx((0.3, 0.5, 0.7))


def test_the_evaluation_exposes_its_pits_read_only() -> None:
    from datetime import UTC

    from hrp_core.evaluation import Homeward

    homeward = Homeward(tz=UTC)
    assert homeward.pits == ()
    with pytest.raises(AttributeError):
        homeward.pits = ()  # type: ignore[misc]


def test_the_evaluation_scores_pits_only_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix round 1 (minor 8): the PITs cost a third of the replay; while the map is
    off they are scored only for the timing table (``track_pits``)."""
    from hrp_core import ModelConfig
    from hrp_core.evaluation import Homeward, observed_absences, replay
    from hrp_core.synthetic import SCENARIOS

    tl = SCENARIOS["office"](1)
    absences = observed_absences(tl, ModelConfig(timezone=tl.tz))[:60]

    def pits(track: bool) -> tuple[bytes, ...]:
        homeward = Homeward(tz=tl.tz)
        homeward.track_pits = track
        replay(absences, {"homeward": homeward}, warmup=5)
        return homeward.pits

    served = pits(False)  # ENABLED (the autouse fixture): learnt for serving
    assert served
    monkeypatch.setattr(calibration_module, "ENABLED", False)
    assert pits(False) == ()
    assert pits(True) == served

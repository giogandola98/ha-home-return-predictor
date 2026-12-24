"""Task 14 part 2: the 8 GPS cells wired into PersonModel (spec §4.6, A10, A11)."""

from __future__ import annotations

import math
from datetime import timedelta
from functools import cache

import pytest
from model_helpers import CONFIG, approach_fixes, away_input, local, next_weekday

from hrp_core import ModelInput, PersonModel, PositionFix, PresenceTransition
from hrp_core.evaluation import replay_full
from hrp_core.evidence import P_MAX, P_MIN
from hrp_core.gps_calibration import (
    A10_CELLS,
    CELL_DEFAULT_LR,
    CELLS,
    GpsCalibration,
    habit_offset,
    posterior,
)
from hrp_core.synthetic import DEFAULT_START, SCENARIOS

RETURN_THRESHOLD = 0.6
DAY = next_weekday(DEFAULT_START, 2)
LEFT = 465.0  # 07:45


def _b0(cell: str) -> float:
    return math.log(CELL_DEFAULT_LR[cell])


def _come_home(model: PersonModel, minute: float = 17 * 60 + 45) -> None:
    model.observe_transition(PresenceTransition(local(DAY, minute), True))
    model.resolve(local(DAY, minute + 10), True)  # the stay is confirmed: closed


# Fixes that classify into each cell at 11:00 (near 5 km, far 40 km).
def _fixes_for(cell: str, minute: float = 11 * 60) -> list[PositionFix]:
    motion, band = cell.split("_")
    dist = 5_000.0 if band == "near" else 40_000.0
    now = local(DAY, minute)
    speed = {"approach": 30.0, "still": 0.0, "receding": -30.0}.get(motion)
    if speed is None:  # silent: one fix, a distance but no speed
        return [PositionFix(now - timedelta(minutes=1), dist, 15.0)]
    return approach_fixes(now, dist, speed)


# ------------------------------------------------------------------- serving
def test_reason_says_gps_none_without_any_fix() -> None:
    """Spec §4.6: router-based presence is habits only, and the reason says so."""
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    pred = model.predict(away_input(DAY, LEFT, 11 * 60, []))
    assert pred.evidence_key is None and pred.reason["gps"] == "none"
    for cell in ("approach_near", "silent_far"):
        pred = model.predict(away_input(DAY, LEFT, 11 * 60, _fixes_for(cell)))
        assert pred.reason["gps"] == cell.split("_")[0]


@pytest.mark.parametrize("cell", CELLS)
def test_predict_classifies_into_the_cell_and_fuses_offset_logistic(cell: str) -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    pred = model.predict(away_input(DAY, LEFT, 11 * 60, _fixes_for(cell)))
    assert pred.evidence_key == cell
    assert pred.likelihood_ratio == pytest.approx(CELL_DEFAULT_LR[cell])
    assert pred.prior_probability is not None
    expected = posterior(pred.prior_probability, model.gps.cells[cell])
    pi = min(max(expected, P_MIN), P_MAX)
    assert pred.reason["probability_bayes"] == pytest.approx(pi, abs=1e-4)
    assert pred.reason["evidence"] == cell
    assert pred.probability == pred.distribution.cdf(CONFIG.horizon_minutes)  # A16


def test_a_learnt_intercept_is_what_predict_uses() -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    inp = away_input(DAY, LEFT, 11 * 60, _fixes_for("approach_near"))
    before = model.predict(inp)
    for _ in range(40):
        model.gps.cells["approach_near"].observe(habit_offset(0.2), False)
    after = model.predict(inp)
    b = model.gps.cells["approach_near"].intercept()
    assert after.likelihood_ratio == pytest.approx(math.exp(b))
    assert after.probability < before.probability


# --------------------------------------------------------------- observation
def test_observation_captures_the_offset_at_observation_time() -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    inp = away_input(DAY, LEFT, 11 * 60, _fixes_for("approach_near"))
    pred = model.predict(inp)
    assert model.observe_gps(inp, pred)
    (obs,) = model.gps.pending
    assert obs.cls == "approach_near"
    assert obs.z == pytest.approx(habit_offset(pred.prior_probability or 0.0), abs=1e-4)
    model.resolve(local(DAY, 13 * 60), False)  # the horizon passed, still away
    assert model.gps.pending  # settled when the absence closes (A11), not before
    _come_home(model)
    state = model.gps.cells["approach_near"].to_dict()
    assert state["o"] == [0]
    assert state["z"] == [pytest.approx(obs.z, abs=1e-4)]


def test_a_return_inside_the_horizon_is_a_positive() -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    inp = away_input(DAY, LEFT, 17 * 60 + 30, _fixes_for("approach_near", 17 * 60 + 30))
    assert model.observe_gps(inp, model.predict(inp))
    model.observe_transition(PresenceTransition(local(DAY, 17 * 60 + 45), True))
    model.resolve(local(DAY, 17 * 60 + 50), True)
    assert model.gps.cells["approach_near"].to_dict()["o"] == [1]
    assert model.gps.cells["approach_near"].intercept() > _b0("approach_near")


@pytest.mark.parametrize("cell", CELLS)
def test_a10_one_did_not_return_through_the_model(cell: str) -> None:
    """A10: one "did not return" moves the intercept of a cell A10 binds by <= 0.3; a
    silent cell (ruling C1, N(b0, 1)) by <= 1.0."""
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    before = model.gps.cells[cell].intercept()
    inp = away_input(DAY, LEFT, 11 * 60, _fixes_for(cell))
    assert model.observe_gps(inp, model.predict(inp))
    _come_home(model)  # at 17:45: the 11:00 observation did not return within 90 min
    assert len(model.gps.cells[cell]) == 1
    limit = 0.3 if cell in A10_CELLS else 1.0
    assert 0.0 < before - model.gps.cells[cell].intercept() <= limit


# ---------------------------------------------------------------- persistence
def test_cells_and_pending_survive_a_restart() -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    inp = away_input(DAY, LEFT, 11 * 60, _fixes_for("still_far"))
    model.observe_gps(inp, model.predict(inp))
    model.gps.cells["approach_near"].observe(-1.0, True)
    block = model.to_dict()["gps"]
    assert set(block["cells"]) == set(CELLS)
    assert "lr" not in block
    assert all(len(row) == 4 for row in block["pending"])
    restored = PersonModel.from_dict(model.to_dict(), CONFIG)
    assert restored.gps.to_dict() == model.gps.to_dict()
    assert restored.gps.pending == model.gps.pending
    assert not restored.gps_warm_pending


def test_a_corrupt_cell_falls_back_alone() -> None:
    model = PersonModel(CONFIG)
    model.gps.cells["still_near"].observe(0.5, True)
    data = model.to_dict()
    data["gps"]["cells"]["approach_near"] = {"z": [1.0], "o": []}
    restored = PersonModel.from_dict(data, CONFIG)
    assert restored.gps.cells["still_near"].to_dict() == {"z": [0.5], "o": [1]}
    assert restored.gps.cells["approach_near"].to_dict() == {"z": [], "o": []}


@pytest.mark.parametrize("cells", [None, "x", [1, 2]])
def test_a_corrupt_cells_block_relearns_from_the_recorder(cells: object) -> None:
    data = PersonModel(CONFIG).to_dict()
    data["gps"]["cells"] = cells
    restored = PersonModel.from_dict(data, CONFIG)
    assert all(len(restored.gps.cells[c]) == 0 for c in CELLS)
    assert restored.gps_warm_pending


def test_a_0_6_block_starts_the_cells_from_defaults_and_rewarms() -> None:
    """0.6.0 wrote the LR counts (``lr``) and 3-field pending rows: neither is kept."""
    t = local(DAY, 600).isoformat()
    end = local(DAY, 690).isoformat()
    old = {
        "lr": {"returned": {"approach": 30.0}, "not_returned": {"approach": 1.0}, "v": 2},
        "pending": [[t, "approach_fast_near", end]],
        "segments": {"key": None, "seen": {}, "calm": None},
        "h": CONFIG.horizon_minutes,
        "warm": False,
    }
    data = PersonModel(CONFIG).to_dict()
    data["gps"] = old
    restored = PersonModel.from_dict(data, CONFIG)
    assert restored.gps.pending == []
    assert all(restored.gps.cells[c].intercept() == pytest.approx(_b0(c)) for c in CELLS)
    assert restored.gps_warm_pending  # the cells are learnt from the recorder


def test_the_new_block_reads_in_the_0_6_layout() -> None:
    """Rollback: 0.6.0 reads ``lr`` (missing: defaults) and unpacks pending rows as
    ``ts, cls, end`` (a 4-field row raises ValueError there and is skipped)."""
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    inp = away_input(DAY, LEFT, 11 * 60, _fixes_for("approach_near"))
    model.observe_gps(inp, model.predict(inp))
    block = model.to_dict()["gps"]
    assert "lr" not in block and block["pending"]
    for row in block["pending"]:
        with pytest.raises(ValueError):
            _ts, _cls, _end = row
    assert isinstance(block["segments"], dict)


def test_gps_calibration_round_trip_and_garbage() -> None:
    gps = GpsCalibration()
    gps.cells["silent_near"].observe(0.25, False)
    assert GpsCalibration.from_dict(gps.to_dict()).to_dict() == gps.to_dict()
    for junk in (None, "x", {"pending": "x", "segments": "x", "cells": {"a": 1}}):
        assert GpsCalibration.from_dict(junk).to_dict() == GpsCalibration().to_dict()


# ---------------------------------------------------------------------- warm
def test_load_history_warms_the_cells_with_habit_offsets() -> None:
    tl = SCENARIOS["office"](1)
    model = PersonModel(CONFIG)
    cut = DEFAULT_START + timedelta(days=21)
    until = local(cut, 0)
    trans = [t for t in tl.transitions if t.ts < until]
    fixes = [f for f in tl.fixes if f.ts < until]
    model.load_history(trans, fixes)
    assert model.gps.has_observations()
    near = model.gps.cells["approach_near"]
    assert len(near) > 5
    zs = near.to_dict()["z"]
    assert len(set(zs)) > 1  # the habit offset of each sample, not a constant
    assert near.intercept() > _b0("approach_near") - 0.3


# -------------------------------------------------------------- scenarios
@cache
def _replay(name: str, gps: bool = True):  # type: ignore[no-untyped-def]
    tl = SCENARIOS[name](1)
    if not gps:
        tl.fixes, tl._fix_times = [], []  # noqa: SLF001
    model = PersonModel(CONFIG)
    return tl, model, replay_full(tl, CONFIG, model=model)


def test_a11_holiday_driving_records_nothing() -> None:
    """A11: no calibration observation from the trip reaches the cells.

    Far from home nothing is observed (no return within the horizon is possible); the
    departure leg is queued like any departure and dropped when the absence closes
    as a trip.
    """
    tl, model, steps = _replay("holiday_driving_far")
    hol = next(a for a in tl.absences if a.kind == "trip")
    during = [s for s in steps if hol.left_at <= s.ts < hol.returned_at]
    assert during
    far = [s for s in during if s.ts - hol.left_at > timedelta(hours=2)]
    assert far and not any(s.logged for s in far)
    assert any(s.logged for s in steps)  # positive control: routine days do observe
    # replay the trip alone: the cells learn nothing from it
    probe = PersonModel(CONFIG)
    before = probe.gps.to_dict()["cells"]
    trip_only = SCENARIOS["holiday_driving_far"](1)
    trip_only.absences = [hol]
    replay_full(trip_only, CONFIG, model=probe)
    assert probe.gps.to_dict()["cells"] == before and probe.gps.pending == []


def test_no_gps_is_habits_only() -> None:
    _tl, model, steps = _replay("office", gps=False)
    assert steps
    for s in steps:
        p = s.prediction
        assert p.evidence_key is None and not s.logged
        assert p.probability == pytest.approx(p.prior_probability, abs=1e-9)
    assert not model.gps.has_observations()


def test_drive_by_lowers_approach_near_but_the_real_return_is_a_hit() -> None:
    tl, model, steps = _replay("daily_drive_by")
    assert model.gps.cells["approach_near"].intercept() < _b0("approach_near")
    h = timedelta(minutes=CONFIG.horizon_minutes)
    days = [a for a in tl.absences if a.drive_by_at is not None]
    assert len(days) > 30
    hits = 0
    for ab in days:
        window = [s for s in steps if ab.returned_at - h <= s.ts < ab.returned_at]
        hits += any(s.prediction.probability >= RETURN_THRESHOLD for s in window)
    assert hits >= 0.95 * len(days)


def test_inputs_without_fixes_have_no_cell() -> None:
    model = PersonModel(CONFIG)
    pred = model.predict(ModelInput(now=local(DAY, 600), is_home=False, left_at=local(DAY, LEFT)))
    assert pred.evidence_key is None and pred.likelihood_ratio == 1.0
    assert pred.probability == pytest.approx(pred.prior_probability, abs=1e-9)


# ------------------------------------------- warm-up off the integration's lock
def _office_history(days: int = 21):  # type: ignore[no-untyped-def]
    tl = SCENARIOS["office"](1)
    until = local(DEFAULT_START + timedelta(days=days), 0)
    return (
        [t for t in tl.transitions if t.ts < until],
        [f for f in tl.fixes if f.ts < until],
    )


def test_the_warm_up_offsets_come_with_the_replay_job() -> None:
    """Under the lock ``load_history`` only samples the fixes; the habit offsets and
    the fit run in ``run_rescore`` (no lock) and land with ``apply_rescore``."""
    from hrp_core.model import run_rescore

    trans, fixes = _office_history()
    model = PersonModel(CONFIG)
    model.load_history(trans, fixes, rescore=False)
    assert not model.gps.has_observations()  # nothing fitted under the lock
    assert model.gps_warm_pending and model.needs_rescore()
    assert model.to_dict()["gps"]["warm"] is True  # owed across a restart
    job = model.rescore_job()
    assert job is not None and job.gps_samples
    result = run_rescore(job)
    assert result.gps is not None and len(result.gps) == len(job.gps_samples)
    assert model.apply_rescore(job, result)
    assert model.gps.has_observations() and not model.gps_warm_pending
    assert model.to_dict()["gps"]["warm"] is False
    assert model.rescore_job() is None  # nothing owed any more


def test_a_warm_up_replayed_on_an_old_store_is_not_applied() -> None:
    """A live close during the warm-up: the stale replay is refused, the next one is
    applied, and the live observation settled meanwhile survives the relearn."""
    from hrp_core.model import run_rescore

    trans, fixes = _office_history()
    model = PersonModel(CONFIG)
    model.load_history(trans, fixes, rescore=False)
    job = model.rescore_job()
    assert job is not None
    late = trans[-1].ts + timedelta(days=1)
    model.observe_transition(PresenceTransition(late, False))
    now = late + timedelta(hours=2)
    inp = ModelInput(now=now, is_home=False, left_at=late, fixes=approach_fixes(now, 5000, 30))
    pred = model.predict(inp)
    assert pred.evidence_key == "approach_near" and model.observe_gps(inp, pred)
    z = model.gps.pending[0].z
    model.observe_transition(PresenceTransition(now + timedelta(minutes=30), True))
    model.resolve(now + timedelta(minutes=45), True)  # a close: the store moved on
    assert not model.apply_rescore(job, run_rescore(job))
    assert model.gps_warm_pending and model.needs_rescore()
    samples = sum(1 for x, _ in job.gps_samples or () if x[0] == "approach_near")
    model.rescore()
    assert not model.needs_rescore() and not model.gps_warm_pending
    near = model.gps.cells["approach_near"].to_dict()
    assert len(near["o"]) == samples + 1  # the warm-up plus the live observation
    assert near["o"][-1] == 1 and near["z"][-1] == pytest.approx(z, abs=1e-4)


def test_an_arrival_without_a_known_departure_drops_the_pending_rows() -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    inp = away_input(DAY, LEFT, 11 * 60, _fixes_for("approach_near"))
    assert model.observe_gps(inp, model.predict(inp))
    model._away_since = None  # noqa: SLF001 - departure unknown (e.g. lost at a restart)
    model.observe_transition(PresenceTransition(local(DAY, 11 * 60 + 20), True))
    assert model.gps.pending == []
    assert len(model.gps.cells["approach_near"]) == 0  # not settled: no absence to judge


def test_a_recorder_departure_that_moves_the_absence_drops_the_pending_rows() -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, LEFT), False))
    inp = away_input(DAY, LEFT, 11 * 60, _fixes_for("approach_near"))
    assert model.observe_gps(inp, model.predict(inp))
    other = local(DAY, 9 * 60)  # the recorder knows a later departure
    model.load_history(
        [
            PresenceTransition(local(DAY, LEFT), False),
            PresenceTransition(local(DAY, 8 * 60 + 30), True),
            PresenceTransition(other, False),
        ]
    )
    assert model.away_since == other
    assert model.gps.pending == []


def test_the_warm_up_offsets_use_the_habits_before_the_absence() -> None:
    trans, fixes = _office_history()
    model = PersonModel(CONFIG)
    model.load_history(trans, fixes, rescore=False)
    job = model.rescore_job()
    assert job is not None and job.gps_samples
    from hrp_core.experts import Situation
    from hrp_core.habit import Habit
    from hrp_core.model import run_rescore

    result = run_rescore(job)
    assert result.gps is not None
    (cell, left_at, ts, returned), kind_of_day = job.gps_samples[-1]
    history = [e for e in job.episodes if e.kind != "x" and e.returned_at <= left_at]
    p = Habit(history, CONFIG.timezone).distribution(
        Situation(left_at, ts, kind_of_day), job.weights
    )
    # on the habits as served: the timing calibration of the replayed window (16b)
    from hrp_core.calibration import fit_calibration

    p = fit_calibration([*job.kept_pits, *(r.pit for r in result.records)]).apply(p)
    assert result.gps[-1] == (cell, pytest.approx(habit_offset(p.cdf(90.0))), returned)

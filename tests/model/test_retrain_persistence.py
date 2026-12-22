"""Merge on retrain, compact persistence and horizon changes of ``PersonModel``.

(The v0.4 prediction-log tests of this file went with the log in 0.5.0.)
"""

from __future__ import annotations

import dataclasses
import json
from datetime import timedelta

import pytest
from model_helpers import CONFIG, approach_fixes, away_input, drive_person, local

from hrp_core import ModelInput, PresenceTransition
from hrp_core.model import PersonModel
from hrp_core.synthetic import DEFAULT_START, fixed_schedule_person

MAX_STATE_BYTES = 300_000  # spec A14: per person


@pytest.fixture(scope="module")
def long_model() -> tuple[PersonModel, object]:
    """120 simulated days driven like the coordinator."""
    tl = fixed_schedule_person(days=120, seed=1)
    model = PersonModel(CONFIG)
    drive_person(model, tl)
    return model, tl


def _probe_inputs() -> list[ModelInput]:
    day = DEFAULT_START + timedelta(days=121)
    now = local(day, 14 * 60)
    return [
        away_input(day, 330, 820),
        away_input(day, 465, 14 * 60, approach_fixes(now, 9000, 45)),
        ModelInput(now=now, is_home=False, left_at=None),
    ]


def _restore(model: PersonModel, config=CONFIG) -> PersonModel:  # type: ignore[no-untyped-def]
    return PersonModel.from_dict(json.loads(json.dumps(model.to_dict())), config)


def test_retrain_with_recent_history_keeps_learning(long_model) -> None:  # type: ignore[no-untyped-def]
    model, tl = long_model
    model = _restore(model)
    before_eps = model.store.all()
    before_maturity = model.maturity(0.6)
    before_cal = model.engine.calibrator.to_dict()
    assert before_maturity.maturity > 0 and len(before_eps) > 100

    cutoff = tl.absences[-1].returned_at - timedelta(days=10)
    recent = [t for t in tl.transitions if t.ts >= cutoff]
    fixes = [f for f in tl.fixes if f.ts >= cutoff]
    model.load_history(recent, fixes)
    assert model.store.all() == before_eps  # live episodes win over recorder duplicates
    assert model.maturity(0.6) == before_maturity  # same store: same records
    assert model.engine.calibrator.to_dict() == before_cal  # not re-warmed

    # A recorder departure a few minutes off a live one does not replace it (l > r).
    last = tl.absences[-1]
    shifted = [
        PresenceTransition(last.left_at + timedelta(minutes=4), False),
        PresenceTransition(last.returned_at, True),
    ]
    model.load_history(shifted)
    assert len(model.store) == len(before_eps)
    assert model.store.all()[-1].source == "l"

    # replace=True: the store is rebuilt from the given (short) history only.
    model.load_history(recent, fixes, replace=True)
    assert len(model.store) < 25
    assert model.maturity(0.6).scored_absences < before_maturity.scored_absences


def test_merge_warms_calibration_only_when_empty() -> None:
    tl = fixed_schedule_person(days=20, seed=3)
    model = PersonModel(CONFIG)
    calibrator = model.engine.calibrator
    assert not calibrator.has_observations()
    model.load_history(tl.transitions, tl.fixes)
    assert model.engine.calibrator.has_observations()
    warmed = model.engine.calibrator.to_dict()
    model.engine.calibrator.update("approach", True)
    bumped = model.engine.calibrator.to_dict()
    model.load_history(tl.transitions, tl.fixes)
    assert model.engine.calibrator.to_dict() == bumped  # kept, not re-warmed
    model.load_history(tl.transitions, tl.fixes, replace=True)
    assert model.engine.calibrator.to_dict() == warmed


def test_compact_state_size_and_round_trip(long_model) -> None:  # type: ignore[no-untyped-def]
    model, _ = long_model
    state = model.to_dict()
    payload = json.dumps(state)
    assert len(payload) < MAX_STATE_BYTES
    assert len(state["scores"]["i"]) == model.window  # only the maturity window
    restored = PersonModel.from_dict(json.loads(payload), CONFIG)
    assert json.dumps(restored.to_dict()) == payload
    assert restored.records() == model.records()
    assert restored.maturity(0.6) == model.maturity(0.6)
    assert restored.engine.calibrator.to_dict() == model.engine.calibrator.to_dict()
    for inp in _probe_inputs():
        assert restored.predict(inp) == model.predict(inp)


def test_horizon_change_drops_served_bytes_and_replays_habits(
    long_model: tuple[PersonModel, object],
) -> None:
    """A new horizon redefines the target: served bytes go, the habit replay rebuilds."""
    model, _tl = long_model
    state = json.loads(json.dumps(model.to_dict()))
    assert state["scores"]["h"] == CONFIG.horizon_minutes
    assert all(p is not None for p in state["scores"]["p"])

    same = PersonModel.from_dict(state, CONFIG)
    assert same.records() == model.records() and not same.needs_rescore()

    other = dataclasses.replace(CONFIG, horizon_minutes=45.0)
    changed = PersonModel.from_dict(state, other)
    assert changed.store.all() == model.store.all()
    assert changed.records() == [] and changed.needs_rescore()
    assert changed.rescore() > 0
    report = changed.maturity(0.6)
    assert report.scored_absences > 0
    assert all(r.served is None and r.habit is not None for r in changed.records())
    assert changed.to_dict()["scores"]["h"] == 45.0

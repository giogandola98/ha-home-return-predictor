"""Task 16b: the timing calibration wired into ``PersonModel`` (scores, predict, store)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from model_helpers import CONFIG

from hrp_core import ModelInput, PersonModel
from hrp_core import calibration as calibration_module
from hrp_core.base import PresenceTransition
from hrp_core.calibration import decode_pit, fit_calibration
from hrp_core.experts import Situation
from hrp_core.habit import Habit
from hrp_core.survival import apply_evidence

NOW = datetime(2026, 11, 2, 7, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The map is off by default (``calibration.ENABLED``); these tests switch it on."""
    monkeypatch.setattr(calibration_module, "ENABLED", True)


def _late_routine(days: int) -> list[PresenceTransition]:
    """Absences that get 12 min longer every day: the habits always run early."""
    out = []
    for i in range(days, 0, -1):
        left = NOW - timedelta(days=i)
        hours = 6.0 + 0.2 * (days - i)
        out += [
            PresenceTransition(left, False),
            PresenceTransition(left + timedelta(hours=hours), True),
        ]
    return out


def _model(days: int = 40, window: int = 30) -> PersonModel:
    model = PersonModel(CONFIG, window=window)
    model.load_history(_late_routine(days))
    return model


def _away(model: PersonModel, minutes: float) -> ModelInput:
    model.observe_transition(PresenceTransition(NOW, False))
    return ModelInput(now=NOW + timedelta(minutes=minutes), is_home=False, left_at=NOW)


def test_every_record_carries_the_pit_of_its_arrival() -> None:
    model = _model()
    records = model.records()
    assert records and all(r.pit is not None and len(r.pit) == r.n for r in records)
    rec = records[-1]
    ep = next(e for e in model.store.all() if int(e.left_at.timestamp()) == rec.index)
    history = [e for e in model.store.all() if e.returned_at <= ep.left_at]
    t = ep.left_at + timedelta(minutes=10)
    s = Situation(ep.left_at, t, ep.day_type)
    remaining = (ep.returned_at - t).total_seconds() / 60
    expected = Habit(history, model.tz).probability(s, model.weights, remaining)
    assert rec.pit[0] == round(expected * 200)  # exact: the same mixture, one byte
    # a late person: arrivals sit high in the habit distribution
    assert sum(decode_pit(rec.pit)) / rec.n > 0.5


def test_a_live_close_scores_the_pit_too() -> None:
    model = _model()
    left = NOW
    model.observe_transition(PresenceTransition(left, False))
    back = left + timedelta(hours=15)
    model.observe_transition(PresenceTransition(back, True))
    model.resolve(back + timedelta(minutes=30), True)
    rec = model.records()[-1]
    assert rec.index == int(left.timestamp()) and rec.pit is not None and len(rec.pit) == rec.n


def test_predict_serves_the_calibrated_habit_distribution() -> None:
    model = _model()
    cal = model.calibration()
    assert cal.weight == 1.0 and not cal.is_identity
    inp = _away(model, 120)
    pred = model.predict(inp)
    s = Situation(NOW, inp.now, "w" if NOW.weekday() < 5 else "r")
    raw = Habit(model.store.all(), model.tz).distribution(s, model.weights)
    expected = apply_evidence(cal.apply(raw), horizon_minutes=model.horizon)
    assert pred.distribution.values == pytest.approx(expected.values, abs=1e-12)
    # A16: everything is read from the one served distribution
    assert pred.probability == pred.distribution.cdf(model.horizon)
    assert pred.prior_probability == pytest.approx(cal.apply(raw).cdf(model.horizon))
    assert pred.eta == inp.now + timedelta(minutes=pred.distribution.quantile(0.5))
    # later than the raw habits
    assert pred.distribution.quantile(0.5) > raw.quantile(0.5)
    assert pred.reason["calibration_weight"] == 1.0


def test_the_calibration_is_learnt_from_the_window_records() -> None:
    model = _model()
    assert model.calibration() == fit_calibration(r.pit for r in model.records())


def test_off_switch_serves_the_raw_habits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off (the shipped default): the identity, the PITs still scored and stored."""
    model = _model()
    on = model.predict(_away(model, 120))
    monkeypatch.setattr(calibration_module, "ENABLED", False)
    off_model = _model()
    off = off_model.predict(_away(off_model, 120))
    assert off_model.calibration().is_identity
    assert all(r.pit is not None for r in off_model.records())
    assert off.probability != on.probability
    s = Situation(NOW, NOW + timedelta(minutes=120), "w" if NOW.weekday() < 5 else "r")
    raw = Habit(off_model.store.all(), off_model.tz).distribution(s, off_model.weights)
    assert off.prior_probability == pytest.approx(raw.cdf(off_model.horizon))


def test_reset_forgets_the_calibration() -> None:
    model = _model()
    assert not model.calibration().is_identity
    model.reset()
    assert model.calibration().is_identity and model.calibration().absences == 0


def test_exclude_then_include_restores_the_calibration_exactly() -> None:
    model = _model(window=20)
    before = (model.calibration(), model.records())
    start, end = NOW - timedelta(days=12, hours=1), NOW
    assert model.exclude(start, end) > 0
    model.rescore()
    assert model.calibration() != before[0]
    assert model.include(start, end) > 0
    assert not model.needs_rescore()
    assert (model.calibration(), model.records()) == before


def test_the_pits_survive_a_save_and_a_restart() -> None:
    model = _model()
    data = model.to_dict()
    assert len(data["scores"]["u"]) == len(data["scores"]["i"])
    again = PersonModel.from_dict(data, CONFIG, window=30)
    assert not again.needs_rescore()
    assert again.records() == model.records()
    assert again.calibration() == model.calibration()


def test_a_store_of_an_older_core_loads_and_learns_the_pits() -> None:
    """A 0.7.0 (or 0.5.0 + replay) block has no ``u`` column: it loads as it is, owes a
    replay of the window (identity until then), and saves back unchanged before it."""
    model = _model()
    data = model.to_dict()
    old = {**data, "scores": {k: v for k, v in data["scores"].items() if k != "u"}}
    loaded = PersonModel.from_dict(old, CONFIG, window=30)
    assert loaded.calibration().is_identity
    assert loaded.to_dict() == old  # a rollback finds its own block
    assert loaded.needs_rescore()
    loaded.rescore()
    assert all(r.pit is not None for r in loaded.records())
    assert loaded.calibration().weight == 1.0
    # served bytes and q25 counts are kept by the replay
    assert [(r.index, r.served, r.q25_n) for r in loaded.records()] == [
        (r.index, r.served, r.q25_n) for r in model.records()
    ]


def test_a_bad_pit_column_is_ignored() -> None:
    model = _model()
    data = model.to_dict()
    bad = {**data, "scores": {**data["scores"], "u": ["!!", *data["scores"]["u"][1:]]}}
    loaded = PersonModel.from_dict(bad, CONFIG, window=30)
    assert len(loaded.records()) == len(model.records())
    assert loaded.needs_rescore()


def test_three_absences_barely_move_the_distribution() -> None:
    model = _model(days=4)
    cal = model.calibration()
    assert cal.absences <= 4 and cal.weight <= 0.2
    assert cal.max_deviation() <= 0.05


def test_records_without_pit_are_skipped() -> None:
    model = _model()
    stripped = [replace(r, pit=None) for r in model.records()]
    assert fit_calibration(r.pit for r in stripped).is_identity


def test_diagnostics_show_the_map_also_while_it_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    on = model.calibration_state()
    monkeypatch.setattr(calibration_module, "ENABLED", False)
    off = model.calibration_state()
    assert on["enabled"] is True and off["enabled"] is False
    assert {k: v for k, v in off.items() if k != "enabled"} == {
        k: v for k, v in on.items() if k != "enabled"
    }
    assert off["weight"] == 1.0 and off["max_deviation"] > 0
    assert model.calibration().is_identity  # not served


def _old_block_model() -> tuple[PersonModel, dict]:
    """A 0.7.0-style block (no ``u``) of a person with live closes after the history:
    the live records were scored at the weights in force then (not the current ones)."""
    model = PersonModel(CONFIG, window=60)
    model.load_history(_late_routine(30)[:-20])
    for i in range(10, 0, -1):
        left = NOW - timedelta(days=i)
        back = left + timedelta(hours=5 + 0.7 * (i % 4))
        model.observe_transition(PresenceTransition(left, False))
        model.observe_transition(PresenceTransition(back, True))
        model.resolve(back + timedelta(minutes=30), True)
    data = model.to_dict()
    return model, {**data, "scores": {k: v for k, v in data["scores"].items() if k != "u"}}


def test_the_pit_replay_of_an_old_store_changes_nothing_else() -> None:
    """Fix round 1 (I1): a record replayed only for its missing PIT keeps its habit
    bytes and Brier sums; the maturity the user sees does not move."""
    _model_, old = _old_block_model()
    loaded = PersonModel.from_dict(old, CONFIG, window=60)
    before, report = loaded.records(), loaded.maturity(0.6)
    assert loaded.needs_rescore()
    loaded.rescore()
    after = loaded.records()
    assert all(r.pit is not None for r in after)
    assert [replace(r, pit=None) for r in after] == before
    assert loaded.maturity(0.6) == report
    assert not loaded.needs_rescore()


def test_a_stale_habit_side_is_still_rebuilt() -> None:
    """A changed habit version owes the full replay: then the habit bytes are new."""
    _model_, old = _old_block_model()
    stale = {**old, "scores": {**old["scores"], "hv": 0}}
    loaded = PersonModel.from_dict(stale, CONFIG, window=60)
    loaded.rescore()
    fresh = PersonModel.from_dict(old, CONFIG, window=60)
    fresh.rescore()
    assert all(r.pit is not None for r in loaded.records())
    assert [r.habit for r in loaded.records()] != [r.habit for r in fresh.records()]


def test_calibration_weight_is_in_the_reason_only_while_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model()
    assert model.predict(_away(model, 120)).reason["calibration_weight"] == 1.0
    monkeypatch.setattr(calibration_module, "ENABLED", False)
    off = _model()
    assert "calibration_weight" not in off.predict(_away(off, 120)).reason


def test_arrival_pits_are_the_scoring_pits() -> None:
    from hrp_core.habit import EnsembleHabit, arrival_pits
    from hrp_core.scoring import score_episode

    model = _model()
    ep = [e for e in model.store.routine()][-1]
    history = [e for e in model.store.all() if e.returned_at <= ep.left_at]
    scorer = EnsembleHabit(tz=model.tz, horizon_min=model.horizon, weights=model.weights)
    rec = score_episode(history, ep, scorer, None, model.horizon, tz=model.tz)
    assert arrival_pits(Habit(history, model.tz), ep, model.weights) == rec.pit

"""PersonModel lifecycle on the served distribution: purity, persistence, GPS, weights."""

from __future__ import annotations

import json
import logging
from datetime import timedelta

import pytest
from model_helpers import CONFIG, approach_fixes, away_input, drive_person, local, next_weekday

from hrp_core import ModelInput, PersonModel, PresenceTransition, create_model
from hrp_core.ensemble import ALPHA
from hrp_core.experts import EXPERTS
from hrp_core.synthetic import DEFAULT_START, fixed_schedule_person, rotating_shift_person

K = len(EXPERTS)
EQUAL = [1.0 / K] * K


@pytest.fixture(scope="module")
def online_model() -> PersonModel:
    tl = rotating_shift_person(days=45, seed=4)
    model = PersonModel(CONFIG)
    drive_person(model, tl)
    # Leave the model mid-absence so pending observations and state are non-trivial.
    # (whole seconds: the stored presence keeps the departure to the second)
    last = (tl.absences[-1].returned_at + timedelta(hours=2)).replace(microsecond=0)
    model.observe_transition(PresenceTransition(last, False))
    inp = ModelInput(
        now=last + timedelta(minutes=20),
        is_home=False,
        left_at=last,
        fixes=approach_fixes(last + timedelta(minutes=20), 3000, -40),
    )
    model.observe_gps(inp, model.predict(inp))
    return model


def _inputs() -> list[ModelInput]:
    day = next_weekday(DEFAULT_START + timedelta(days=50), 2)
    now = local(day, 14 * 60)
    return [
        away_input(day, 330, 820),
        away_input(day, 810, 1300),
        away_input(day, 465, 14 * 60, approach_fixes(now, 9000, 45)),
        away_input(day, 465, 14 * 60, approach_fixes(now, 60_000, 0.0)),
        ModelInput(now=now, is_home=False, left_at=None),
    ]


def _restore(model: PersonModel) -> PersonModel:
    return PersonModel.from_dict(json.loads(json.dumps(model.to_dict())), CONFIG)


def test_factory() -> None:
    assert isinstance(create_model(CONFIG), PersonModel)


# ------------------------------------------------------------ served distribution
def test_probability_eta_and_prior_are_read_from_the_distribution(
    online_model: PersonModel,
) -> None:
    for inp in _inputs():
        pred = online_model.predict(inp)
        dist = pred.distribution
        assert dist is not None
        assert pred.probability == dist.cdf(CONFIG.horizon_minutes)  # A16, exactly
        assert pred.eta == inp.now + timedelta(minutes=dist.quantile(0.5))  # ETA = median
        assert 0.0 <= pred.prior_probability <= 1.0
        assert pred.reason["active_model"] == "ensemble"
        assert pred.reason["leading_expert"] in {e.name for e in EXPERTS}


def test_gps_moves_the_distribution_not_only_the_number(online_model: PersonModel) -> None:
    day = next_weekday(DEFAULT_START + timedelta(days=50), 2)
    plain = online_model.predict(away_input(day, 465, 14 * 60))
    now = local(day, 14 * 60)
    near = online_model.predict(away_input(day, 465, 14 * 60, approach_fixes(now, 9000, 45)))
    far = online_model.predict(away_input(day, 465, 14 * 60, approach_fixes(now, 60_000, 0.0)))
    assert near.probability > plain.probability
    assert near.eta < plain.eta
    # 60 km at most 90 km/h: not home within 40 min, whatever the habits say
    assert far.distribution.cdf(39.0) == 0.0
    assert far.reason["min_travel_minutes"] == pytest.approx(40.0, abs=0.1)


def test_at_home_prediction() -> None:
    model = PersonModel(CONFIG)
    inp = ModelInput(now=local(DEFAULT_START, 600), is_home=True, left_at=None)
    pred = model.predict(inp)
    assert pred.probability == 1.0 and pred.prior_probability is None and pred.eta is None
    assert pred.is_home and pred.distribution is None
    assert model.observe_gps(inp, pred) is False


def test_cold_start_serves_the_tail() -> None:
    model = PersonModel(CONFIG)
    day = DEFAULT_START
    model.observe_transition(PresenceTransition(local(day, 480), False))
    pred = model.predict(away_input(day, 480, 600))
    assert pred.distribution is not None and 0.0 < pred.probability < 1.0
    assert pred.eta is not None


# -------------------------------------------------------------------- purity
def test_predict_does_not_mutate(online_model: PersonModel) -> None:
    before = json.dumps(online_model.to_dict())
    for inp in _inputs():
        online_model.predict(inp)
    assert json.dumps(online_model.to_dict()) == before


# --------------------------------------------------------------- persistence
def test_json_round_trip_gives_identical_predictions(online_model: PersonModel) -> None:
    payload = json.dumps(online_model.to_dict())
    restored = PersonModel.from_dict(json.loads(payload), CONFIG)
    assert json.dumps(restored.to_dict()) == payload
    assert restored.weights == online_model.weights
    assert restored.gps.pending == online_model.gps.pending
    for inp in _inputs():
        assert restored.predict(inp) == online_model.predict(inp)


def test_weights_learn_from_closed_routine_absences(online_model: PersonModel) -> None:
    w = online_model.weights
    assert w != EQUAL
    assert sum(w) == pytest.approx(1.0) and min(w) >= ALPHA / K * (1 - 1e-9)
    assert online_model.to_dict()["ensemble"] == {"w": w}


def test_a_trip_does_not_move_the_weights() -> None:
    model = PersonModel(CONFIG)
    day = DEFAULT_START
    model.observe_transition(PresenceTransition(local(day, 480), False))
    model.observe_transition(PresenceTransition(local(day, 480 + 60 * 40), True))
    model.resolve(local(day, 480 + 60 * 40 + 30), True)
    assert model.episode_counts()["t"] == 1
    assert model.weights == EQUAL


def test_store_from_0_5_0_loads_with_equal_weights(online_model: PersonModel) -> None:
    """A 0.5.0 person block: no ``ensemble``, v0.4 habit bytes keyed by ``hl``."""
    data = json.loads(json.dumps(online_model.to_dict()))
    del data["ensemble"]
    data["scores"].pop("hv")
    data["scores"]["hl"] = 28.0
    model = PersonModel.from_dict(data, CONFIG)
    assert model.weights == EQUAL
    assert model.store.all() == online_model.store.all()
    assert model.needs_rescore()  # v0.4 habit bytes: replayed with the ensemble
    assert model.rescore() == len(online_model.records())
    assert not model.needs_rescore()
    # served bytes are what the user saw: kept through the habit rebuild
    assert [r.served for r in model.records()] == [r.served for r in online_model.records()]
    assert model.to_dict()["scores"]["hv"] == 2


@pytest.mark.parametrize(
    "block",
    [{"w": [0.5, 0.5]}, {"w": [1.0] * K}, {"w": "x"}, [1, 2, 3]],
)
def test_invalid_weights_start_at_equal_shares(
    online_model: PersonModel, block: object, caplog: pytest.LogCaptureFixture
) -> None:
    data = json.loads(json.dumps(online_model.to_dict()))
    data["ensemble"] = block
    with caplog.at_level(logging.WARNING):
        model = PersonModel.from_dict(data, CONFIG)
    assert model.weights == EQUAL
    assert "ensemble weights" in caplog.text
    assert model.store.all() == online_model.store.all()  # nothing else is lost


# ------------------------------------------------------------------------ GPS
def test_gps_observation_once_per_class_and_resolution() -> None:
    model = PersonModel(CONFIG)
    day = DEFAULT_START
    model.observe_transition(PresenceTransition(local(day, 480), False))
    queued = []
    for minute in (490, 495, 499, 500):
        inp = away_input(day, 480, minute, approach_fixes(local(day, minute), 30_000, 0.0))
        queued.append(model.observe_gps(inp, model.predict(inp)))
    assert queued == [True, False, False, False]  # "still" counts once per absence
    model.resolve(local(day, 560), False)  # horizon not elapsed yet
    assert len(model.gps.pending) == 1
    before = model.gps.to_dict()["cells"]
    model.resolve(local(day, 585), False)  # 490 + 90 elapsed, still away
    assert len(model.gps.pending) == 1  # settled when the absence closes (A11)
    model.observe_transition(PresenceTransition(local(day, 700), True))
    model.resolve(local(day, 710), True)  # the stay is confirmed: no return by 580
    assert model.gps.to_dict()["cells"] != before and model.gps.pending == []
    assert model.gps.cells["still_far"].to_dict()["o"] == [0]


def test_reason_keys(online_model: PersonModel) -> None:
    pred = online_model.predict(_inputs()[2])
    for key in (
        "left_at_local",
        "shift_label",
        "minutes_away",
        "prior",
        "approach_class",
        "approach_speed_kmh",
        "distance_km",
        "lr",
        "eta_source",
        "fusion",
        "active_model",
        "leading_expert",
    ):
        assert key in pred.reason
    assert pred.reason["eta_source"] == "gps"
    json.dumps(pred.reason)


def test_reset_and_reload() -> None:
    tl = fixed_schedule_person(days=20, seed=9)
    model = PersonModel(CONFIG)
    model.load_history(tl.transitions, tl.fixes)
    assert len(model.store.all()) > 15
    model.reset()
    assert model.store.all() == [] and model.weights == EQUAL
    assert model.to_dict() == PersonModel(CONFIG).to_dict()


# ---------------------------------------------------------------- q25 coverage
def test_arrival_q25_coverage_counts_the_published_quartiles() -> None:
    model = PersonModel(CONFIG)
    left = local(DEFAULT_START, 8 * 60)
    model.observe_transition(PresenceTransition(left, False))
    for k in range(1, 20):  # landmarks 10..190 min, q25 published 30 min ahead
        assert model.observe_landmark(left + timedelta(minutes=10 * k), 0.5, q25_minutes=30.0)
    back = left + timedelta(minutes=200)
    model.observe_transition(PresenceTransition(back, True))
    model.resolve(back + timedelta(minutes=30), True)
    rec = model.records()[-1]
    assert (rec.q25_hits, rec.q25_n) == (2, 19)  # only 180 and 190 saw the arrival within 30
    restored = _restore(model)
    assert restored.records() == model.records()
    report = restored.maturity(0.6)
    assert report.arrival_q25_coverage == pytest.approx(2 / 19)
    assert report.served_brier_skill is not None


def test_q25_counts_survive_the_open_absence_across_a_restart() -> None:
    model = PersonModel(CONFIG)
    left = local(DEFAULT_START, 8 * 60)
    model.observe_transition(PresenceTransition(left, False))
    for k in range(1, 10):
        model.observe_landmark(left + timedelta(minutes=10 * k), 0.5, q25_minutes=30.0)
    model = _restore(model)
    for k in range(10, 20):
        model.observe_landmark(left + timedelta(minutes=10 * k), 0.5)  # no q25 published
    back = left + timedelta(minutes=200)
    model.observe_transition(PresenceTransition(back, True))
    model.resolve(back + timedelta(minutes=30), True)
    assert (model.records()[-1].q25_hits, model.records()[-1].q25_n) == (0, 9)


# ------------------------------------------- snapshot rescore and weight warm-up
def test_rescore_job_runs_on_a_snapshot_and_applies(online_model: PersonModel) -> None:
    """I1 (Phase 3 review): the replay runs on a copy, outside any lock."""
    from hrp_core.model import run_rescore

    model, reference = _restore(online_model), _restore(online_model)
    job = model.rescore_job(full=True)
    assert job is not None
    result = run_rescore(job)  # touches no model state
    assert model.records() == online_model.records()
    assert model.apply_rescore(job, result)
    assert reference.rescore(full=True) == len(result.records)
    assert model.records() == reference.records()
    assert model.rescore_job() is None  # nothing left to do


def test_rescore_result_is_dropped_when_the_store_changed(online_model: PersonModel) -> None:
    from hrp_core.model import run_rescore

    model = _restore(online_model)
    job = model.rescore_job(full=True)
    result = run_rescore(job)
    before = model.records()
    away = model.away_since
    back = away + timedelta(hours=3)
    model.observe_transition(PresenceTransition(back, True))
    assert model.resolve(back + timedelta(minutes=10), True) is not None  # a close
    kept = model.records()
    assert not model.apply_rescore(job, result)  # stale snapshot: not applied
    assert model.records() == kept and len(kept) >= len(before) - 1
    # the full replay asked for is still owed: the next rescore redoes it
    assert model.needs_rescore()
    again = model.rescore_job()
    assert again is not None and not again.kept


def test_upgraded_store_warms_the_weights_over_the_stored_past(
    online_model: PersonModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I2: a store without ``ensemble`` (0.5.0, v0.4) replays the weight updates over its
    last routine absences, as they would have been learnt live (equal start)."""
    import hrp_core.model as model_module

    assert model_module.WARMUP_ABSENCES == 60
    data = json.loads(json.dumps(online_model.to_dict()))
    del data["ensemble"]
    model = PersonModel.from_dict(data, CONFIG)
    assert model.weights == EQUAL and model.needs_rescore()
    routine = [e for e in model.store.all() if e.kind == "e"]
    monkeypatch.setattr(model_module, "WARMUP_ABSENCES", len(routine))  # the whole past
    model.rescore()  # ... learns the live weights again
    assert model.weights == pytest.approx(online_model.weights, abs=1e-12)
    assert not model.needs_rescore()
    assert model.to_dict()["ensemble"]["w"] == pytest.approx(online_model.weights, abs=1e-12)


def test_stored_weights_are_not_warmed_again(online_model: PersonModel) -> None:
    model = _restore(online_model)
    weights = model.weights
    model.rescore(full=True)
    assert model.weights == weights


def test_eta_source_is_the_served_distribution_source(online_model: PersonModel) -> None:
    """M7: one GPS-source rule (kinematic share > 0.01 or a travel bound) for the
    person's ``eta_source`` and the house ``source``."""
    seen = set()
    for inp in _inputs():
        if inp.left_at is None:
            continue
        pred = online_model.predict(inp)
        dist = pred.distribution
        assert pred.reason["eta_source"] == dist.source
        seen.add((dist.kinematic_mass > 0, dist.min_minutes > 0, dist.source))
    # a stationary phone far away: only the travel bound, still a GPS source
    assert (False, True, "gps") in seen, seen


def test_an_owed_warmup_and_replay_survive_a_save(online_model: PersonModel) -> None:
    """N1: saved before the replay is applied, a 0.5.0 store is still owed both."""
    data = json.loads(json.dumps(online_model.to_dict()))
    del data["ensemble"]
    data["scores"].pop("hv")
    data["scores"]["hl"] = 28.0
    model = PersonModel.from_dict(data, CONFIG)
    assert model.needs_rescore() and model._needs_warmup  # noqa: SLF001
    saved = json.loads(json.dumps(model.to_dict()))
    assert "ensemble" not in saved  # the equal shares are not learnt weights
    again = PersonModel.from_dict(saved, CONFIG)
    assert again.needs_rescore() and again._needs_warmup  # noqa: SLF001
    assert again._habit_stale  # noqa: SLF001  # the 0.5.0 habit bytes are still owed
    again.rescore()
    done = json.loads(json.dumps(again.to_dict()))
    assert "ensemble" in done and done["scores"]["hv"] == 2
    final = PersonModel.from_dict(done, CONFIG)
    assert not final.needs_rescore()

"""``PersonModel``: episode store, landmarks, scores, GPS state, persistence."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import legacy_prior as prior
import pytest
from model_helpers import CONFIG, approach_fixes, drive_person

from hrp_core import ModelInput, PresenceTransition
from hrp_core.episodes import MIN_HOME_STAY_MINUTES, EpisodeStore
from hrp_core.evaluation import HabitPrior
from hrp_core.maturity import DEFAULT_WINDOW
from hrp_core.model import MISSING, PersonModel
from hrp_core.scoring import replay_scores
from hrp_core.synthetic import fixed_schedule_person
from hrp_core.types import Episode

T0 = datetime(2026, 3, 2, 7, 0, tzinfo=UTC)  # a Monday
STAY = timedelta(minutes=MIN_HOME_STAY_MINUTES)


def _away(model: PersonModel, left: datetime, minutes: int, fixes=None) -> None:  # type: ignore[no-untyped-def]
    """Predict + landmark every 10 minutes of an absence that started at ``left``."""
    for k in range(1, minutes // 10 + 1):
        now = left + timedelta(minutes=10 * k)
        if now >= left + timedelta(minutes=minutes):
            break
        inp = ModelInput(now=now, is_home=False, left_at=left, fixes=fixes(now) if fixes else ())
        pred = model.predict(inp)
        model.observe_gps(inp, pred)
        model.observe_landmark(now, pred.probability)


def _day(model: PersonModel, left: datetime, hours: float, fixes=None) -> Episode | None:  # type: ignore[no-untyped-def]
    model.observe_transition(PresenceTransition(left, False))
    _away(model, left, int(hours * 60), fixes)
    back = left + timedelta(hours=hours)
    model.observe_transition(PresenceTransition(back, True))
    return model.resolve(back + STAY, True)


def test_close_appends_one_live_episode_with_served_landmarks() -> None:
    model = PersonModel(CONFIG)
    for d in range(10):
        _day(model, T0 + timedelta(days=d), 9)
    eps = model.store.all()
    assert len(eps) == 10 and {e.source for e in eps} == {"l"} and {e.kind for e in eps} == {"e"}
    rec = model.records()[-1]
    assert rec.n == 53 and rec.served is not None and len(rec.served) == rec.n
    assert MISSING not in rec.served
    report = model.maturity(0.6)
    assert report.scored_absences == 10 and report.episodes == 10


def test_arrival_closes_only_after_the_minimum_stay_and_a_blip_continues() -> None:
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(T0, False))
    _away(model, T0, 180)
    sampled = model.open_buffer()
    back = T0 + timedelta(hours=3)
    assert model.observe_transition(PresenceTransition(back, True)) is None
    assert model.resolve(back + timedelta(minutes=2), True) is None  # not yet confirmed
    assert len(model.store) == 0
    model.observe_transition(PresenceTransition(back + timedelta(minutes=3), False))
    assert model.away_since == T0 and model.open_buffer() == sampled  # same absence
    final = T0 + timedelta(hours=5)
    model.observe_transition(PresenceTransition(final, True))
    episode = model.resolve(final + STAY, True)
    assert episode is not None and episode.left_at == T0 and episode.returned_at == final
    assert len(model.store) == 1


def test_short_absence_dropped_and_long_absence_is_a_trip_without_record() -> None:
    model = PersonModel(CONFIG)
    assert _day(model, T0, 0.1) is None  # 6 minutes: GPS noise
    trip = _day(model, T0 + timedelta(days=1), 40)
    assert trip is not None and trip.kind == "t"
    assert model.records() == [] and model.store.all() == [trip]


def test_restart_mid_absence_keeps_one_episode_and_both_halves() -> None:
    model = PersonModel(CONFIG)
    for d in range(5):
        _day(model, T0 + timedelta(days=d), 9)
    left = T0 + timedelta(days=5)
    model.observe_transition(PresenceTransition(left, False))
    _away(model, left, 60)  # landmarks 1-5
    first = model.open_buffer()
    restored = PersonModel.from_dict(json.loads(json.dumps(model.to_dict())), CONFIG)
    assert restored.away_since == left and restored.open_buffer() == first
    # down for 30 minutes, then sampled again from 100 minutes on
    for k in range(10, 18):
        now = left + timedelta(minutes=10 * k)
        inp = ModelInput(now=now, is_home=False, left_at=left)
        restored.observe_landmark(now, restored.predict(inp).probability)
    back = left + timedelta(minutes=185)
    restored.observe_transition(PresenceTransition(back, True))
    episode = restored.resolve(back + STAY, True)
    assert episode is not None and episode.left_at == left
    assert len(restored.store) == 6
    rec = restored.records()[-1]
    assert rec.index == int(left.timestamp()) and rec.n == 18
    assert rec.served[:5] == first
    assert rec.served[5:9] == rec.habit[5:9]  # the gap takes the habit replay
    assert MISSING not in rec.served


def test_predict_depends_on_the_store_weights_and_gps_only() -> None:
    """The live path and a store built from the recorder predict alike once they hold
    the same episodes, weights and GPS counts (GPS fusion included)."""
    tl = fixed_schedule_person(days=30, seed=2)
    model = PersonModel(CONFIG)
    drive_person(model, tl)
    other = PersonModel(CONFIG)
    # the store keeps whole seconds (schema v3)
    other.load_history(
        [PresenceTransition(t.ts.replace(microsecond=0), t.is_home) for t in tl.transitions]
    )
    assert other.weights != model.weights  # the recorder history does not train them
    other._ensemble = model._ensemble  # noqa: SLF001
    other._gps = model.gps  # noqa: SLF001
    left = tl.absences[-1].returned_at + timedelta(hours=14)
    model.observe_transition(PresenceTransition(left, False))
    other.observe_transition(PresenceTransition(left, False))
    now = left + timedelta(hours=8)
    inp = ModelInput(now=now, is_home=False, left_at=left, fixes=approach_fixes(now, 6000, 40))
    ours, theirs = model.predict(inp), other.predict(inp)
    assert ours == theirs
    assert ours.likelihood_ratio > 1.0 and ours.probability > ours.prior_probability


def test_gps_calibration_survives_a_restart() -> None:
    tl = fixed_schedule_person(days=20, seed=4)
    model = PersonModel(CONFIG)
    drive_person(model, tl)
    assert model.gps.has_observations()
    restored = PersonModel.from_dict(json.loads(json.dumps(model.to_dict())), CONFIG)
    assert restored.gps.to_dict()["cells"] == model.gps.to_dict()["cells"]
    assert restored.gps.pending == model.gps.pending  # noqa: SLF001


def test_persisted_scores_cover_only_the_window() -> None:
    model = PersonModel(CONFIG, window=5)
    for d in range(12):
        _day(model, T0 + timedelta(days=d), 9)
    state = model.to_dict()
    assert len(state["scores"]["i"]) == 5 and len(model.records()) == 5
    assert state["scores"]["i"] == [int((T0 + timedelta(days=d)).timestamp()) for d in range(7, 12)]


def test_load_history_merges_recorder_episodes_and_live_wins() -> None:
    model = PersonModel(CONFIG)
    _day(model, T0, 9)
    recorder = [
        PresenceTransition(T0 - timedelta(days=1), False),
        PresenceTransition(T0 - timedelta(days=1) + timedelta(hours=8), True),
        PresenceTransition(T0 + timedelta(minutes=3), False),  # the live one, 3 min off
        PresenceTransition(T0 + timedelta(hours=9), True),
    ]
    assert model.load_history(recorder) == 1
    assert [e.source for e in model.store.all()] == ["r", "l"]


def test_reset_forgets_everything_and_moves_the_version() -> None:
    model = PersonModel(CONFIG)
    _day(model, T0, 9)
    version = model.version
    model.reset()
    assert len(model.store) == 0 and model.records() == [] and model.version > version
    assert not model.gps.has_observations()


def test_corrupt_blocks_fall_back_to_defaults() -> None:
    model = PersonModel(CONFIG)
    for d in range(3):
        _day(model, T0 + timedelta(days=d), 9)
    state = json.loads(json.dumps(model.to_dict()))
    state["scores"]["hp"][0] = "not base64!"
    state["gps"] = "garbage"
    state["open"] = {"t0": 1, "p": "AAAA"}  # another absence
    restored = PersonModel.from_dict(state, CONFIG)
    assert restored.records() == [] and restored.needs_rescore()
    assert not restored.gps.has_observations()
    assert restored.rescore() == 3


def _store(n: int) -> EpisodeStore:
    eps = []
    for d in range(n):
        left = T0 + timedelta(days=d * 0.5)
        eps.append(Episode(left, left + timedelta(hours=3 + (d % 5)), "e", "w", "m"))
    return EpisodeStore(eps)


def test_replay_overhead_at_5000_episodes() -> None:
    """History build + duration baseline of ``replay_scores`` with a free habit predictor.

    Task 9 measurement: 18.4 s before (baseline re-sorted every history), 1.0 s after
    (pools kept sorted incrementally); the history slicing alone 3.3 s -> 0.2 s.
    """
    store = _store(5000)
    start = time.process_time()  # CPU time: robust to a parallel run (-n 2) or load
    out = replay_scores(store, lambda h, left, now: 0.5, 90.0, tz=UTC)
    elapsed = time.process_time() - start
    assert len(out) == 5000
    assert elapsed < 4.0, elapsed  # ~1 s on the dev machine; CI margin


def test_incremental_baseline_matches_the_plain_one() -> None:
    from hrp_core.scoring import score_episode

    store = _store(40)
    habit = HabitPrior(prior, tz=UTC)
    replayed = replay_scores(store, habit, 90.0, tz=UTC)
    eps = store.all()
    for i in (0, 5, 39):
        history = [e for e in eps if e.returned_at <= eps[i].left_at]
        assert score_episode(history, eps[i], habit, None, 90.0, tz=UTC) == replayed[i]


def test_rescore_of_the_window_at_5000_episodes_is_bounded() -> None:
    # learnt weights stored: the plain window replay (no weight warm-up, see test_model)
    weights = {"w": [1.0 / 9] * 9}
    data = {"episodes": _store(5000).to_columns(), "ensemble": weights}
    model = PersonModel.from_dict(data, CONFIG)
    start = time.process_time()  # CPU time: robust to a parallel run (-n 2) or load
    assert model.rescore() == 60
    elapsed = time.process_time() - start
    assert model.maturity(0.6).scored_absences == 60
    assert elapsed < 45.0, elapsed  # 0.6.0: ~21 s CPU; the margin is for slower runners


@pytest.mark.parametrize("only", [None, set()])
def test_replay_only_filter(only) -> None:  # type: ignore[no-untyped-def]
    store = _store(20)
    habit = HabitPrior(prior, tz=UTC)
    full = replay_scores(store, habit, 90.0, tz=UTC)
    some = replay_scores(store, habit, 90.0, tz=UTC, only=only)
    assert some == (full if only is None else [])
    picked = {full[3].index, full[17].index}
    assert replay_scores(store, habit, 90.0, tz=UTC, only=picked) == [full[3], full[17]]


def test_load_history_compares_the_absence_start_at_whole_seconds() -> None:
    model = PersonModel(CONFIG)
    left = T0 + timedelta(days=3)
    model.observe_transition(PresenceTransition(left, False))
    _away(model, left, 60)
    buffer = model.open_buffer()
    # the recorder reports the same departure with a sub-second part
    model.load_history([PresenceTransition(left + timedelta(microseconds=400_000), False)])
    assert model.away_since == left and model.open_buffer() == buffer


def test_gps_pending_and_segments_are_dropped_on_a_horizon_change() -> None:
    tl = fixed_schedule_person(days=20, seed=4)
    model = PersonModel(CONFIG)
    drive_person(model, tl)
    left = tl.absences[-1].returned_at + timedelta(hours=14)
    model.observe_transition(PresenceTransition(left, False))
    now = left + timedelta(hours=8)
    inp = ModelInput(now=now, is_home=False, left_at=left, fixes=approach_fixes(now, 6000, 40))
    model.observe_gps(inp, model.predict(inp))
    state = json.loads(json.dumps(model.to_dict()))
    assert state["gps"]["h"] == CONFIG.horizon_minutes and state["gps"]["pending"]
    same = PersonModel.from_dict(state, CONFIG)
    assert same.gps.pending  # noqa: SLF001
    other = PersonModel.from_dict(state, replace(CONFIG, horizon_minutes=60.0))
    assert other.gps.pending == []  # noqa: SLF001
    assert other.gps.to_dict()["cells"] == model.gps.to_dict()["cells"]


def test_habit_bytes_are_rebuilt_when_the_habit_configuration_changes() -> None:
    model = PersonModel(CONFIG, window=5)
    for d in range(8):
        _day(model, T0 + timedelta(days=d), 9)
    state = json.loads(json.dumps(model.to_dict()))
    assert {"h", "hv", "th"} <= set(state["scores"])
    same = PersonModel.from_dict(state, CONFIG, window=5)
    assert not same.needs_rescore() and same.rescore() == 0
    # the half-life option no longer shapes the habits (0.6.0): nothing to rebuild
    changed = replace(CONFIG, half_life_days=CONFIG.half_life_days * 2)
    assert not PersonModel.from_dict(state, changed, window=5).needs_rescore()
    older = json.loads(json.dumps(state))
    older["scores"]["hv"] = 1  # another habit model
    other = PersonModel.from_dict(older, CONFIG, window=5)
    assert other.needs_rescore()
    assert other.rescore() == 5
    # served bytes survive (same horizon), the habit side is the new replay
    assert [r.served for r in other.records()] == [r.served for r in model.records()]
    trip = replace(CONFIG, trip_absence_hours=CONFIG.trip_absence_hours + 12)
    assert PersonModel.from_dict(state, trip, window=5).needs_rescore()


def test_migrated_person_without_gps_block_waits_for_the_recorder_warm() -> None:
    tl = fixed_schedule_person(days=20, seed=4)
    donor = PersonModel(CONFIG)
    drive_person(donor, tl)
    state = json.loads(json.dumps(donor.to_dict()))
    assert PersonModel(CONFIG).gps_warm_pending is False
    assert PersonModel.from_dict(state, CONFIG).gps_warm_pending is False
    del state["gps"]  # as migrated from v0.4 (D2)
    model = PersonModel.from_dict(state, CONFIG)
    assert model.gps_warm_pending
    # a live observation first must not stop the warm from the recorder
    model.gps.cells = donor.gps.cells
    assert model.gps.has_observations()
    assert model.to_dict()["gps"]["warm"] is True
    model.load_history(tl.transitions, tl.fixes)
    assert not model.gps_warm_pending and model.to_dict()["gps"]["warm"] is False
    assert PersonModel.from_dict(model.to_dict(), CONFIG).gps_warm_pending is False


def test_reset_keeps_the_counters_moving() -> None:
    model = PersonModel(CONFIG)
    _day(model, T0, 9)
    version, buffer = model.version, model.buffer_version
    model.reset()
    assert model.version > version and model.buffer_version > buffer
    assert model.window == DEFAULT_WINDOW and model.config is CONFIG


@pytest.mark.parametrize("bad", ["list", "text", "none", "lr"])
def test_malformed_gps_cells_keep_the_episodes_and_wait_for_the_warm(bad: str) -> None:
    model = PersonModel(CONFIG)
    for d in range(4):
        _day(model, T0 + timedelta(days=d), 9)
    state = json.loads(json.dumps(model.to_dict()))
    if bad == "lr":  # a 0.6.0 block: LR counts, no cells
        state["gps"]["lr"] = state["gps"].pop("cells")
    else:
        state["gps"]["cells"] = {"list": ["approach_near"], "text": "abc", "none": None}[bad]
    restored = PersonModel.from_dict(state, CONFIG)
    assert restored.store.all() == model.store.all()
    assert restored.gps_warm_pending
    assert not restored.gps.has_observations()


def test_live_record_equals_the_full_replay_with_a_trip_in_the_history() -> None:
    """Trips stay in every risk set (spec §4.4): the live close and the replay agree."""
    model = PersonModel(CONFIG)
    model._learn = lambda history, episode: None  # type: ignore[method-assign]  # same weights
    for d in range(12):
        _day(model, T0 + timedelta(days=d), 9)
    _day(model, T0 + timedelta(days=12), 60)  # a trip (> 36 h)
    for d in range(16, 22):
        _day(model, T0 + timedelta(days=d), 9)
    assert {e.kind for e in model.store.all()} == {"e", "t"}
    live = {r.index: r.habit for r in model.records()}
    model.rescore(full=True)
    replayed = {r.index: r.habit for r in model.records()}
    after_trip = [i for i in live if i > int((T0 + timedelta(days=13)).timestamp())]
    assert after_trip
    assert all(replayed[i] == live[i] for i in live), [i for i in live if replayed[i] != live[i]]


def test_short_memory_half_life_rebuilds_the_habit_side_only() -> None:
    """A changed short-memory half-life replays the habit bytes; a store written
    before the option existed (no ``sm``) counts as the default 30 days."""
    model = PersonModel(CONFIG, window=5)
    for d in range(8):
        _day(model, T0 + timedelta(days=d), 9)
    state = json.loads(json.dumps(model.to_dict()))
    assert state["scores"]["sm"] == 30.0
    older = json.loads(json.dumps(state))
    del older["scores"]["sm"]  # 0.8.0 and older
    assert not PersonModel.from_dict(older, CONFIG, window=5).needs_rescore()
    changed = replace(CONFIG, short_memory_half_life_days=10.0)
    assert PersonModel.from_dict(state, changed, window=5).needs_rescore()
    assert PersonModel.from_dict(older, changed, window=5).needs_rescore()

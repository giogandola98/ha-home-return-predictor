"""Per-episode scoring: landmarks, alarm runs, served bytes, deterministic replay."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from hrp_core.episodes import EpisodeStore
from hrp_core.evaluation import DurationOnly
from hrp_core.scoring import (
    alarm_runs,
    decode_served,
    encode_served,
    landmarks,
    replay_scores,
    score_episode,
)
from hrp_core.types import Episode

T0 = datetime(2026, 3, 2, 8, 0, tzinfo=UTC)
HORIZON = 90.0


def _ep(day: int, minutes: int, kind: str = "e") -> Episode:
    left = T0 + timedelta(days=day)
    return Episode(left, left + timedelta(minutes=minutes), kind, "w", "l")


def _habit(history, left_at, now) -> float:
    return 0.3 if not history else min(0.95, 0.2 + 0.1 * len(history))


def _store(n: int = 12) -> EpisodeStore:
    s = EpisodeStore(_ep(d, 300 + 7 * d) for d in range(n))
    s.add(_ep(n, 60 * 50, "e"))
    return s


def test_landmarks_basic_and_cap() -> None:
    marks = landmarks(T0, T0 + timedelta(minutes=35))
    assert marks == [T0 + timedelta(minutes=m) for m in (10, 20, 30)]
    assert landmarks(T0, T0 + timedelta(minutes=30)) == marks[:2]  # strictly before return
    assert landmarks(T0, T0 + timedelta(minutes=5)) == []
    capped = landmarks(T0, T0 + timedelta(minutes=105), max_n=4)
    assert capped == [T0 + timedelta(minutes=m) for m in (70, 80, 90, 100)]  # arrival end


def test_served_round_trip() -> None:
    probs = [i / 200 for i in range(201)] + [0.1234, 0.9999]
    data = encode_served(probs)
    assert max(data) <= 200 and len(data) == len(probs)
    for p, q in zip(probs, decode_served(data), strict=True):
        assert abs(p - q) <= 0.005
    assert encode_served([0.5]) == bytes([100])


def test_alarm_on_only_in_last_hour_is_a_hit() -> None:
    n = 12
    probs = [0.0] * 6 + [0.9] * 6
    outcomes = [0] * 3 + [1] * 9  # return within 90 min: last 9 landmarks
    r = alarm_runs(probs, outcomes, 0.6)
    assert r.hit and r.false_alarms == 0 and r.lead_min == 60
    assert (r.alarm_entries, r.true_alarm_entries) == (6, 6) and n == len(probs)


def test_alarm_mid_absence_then_off_is_a_false_alarm() -> None:
    probs = [0.0] * 3 + [0.9] * 6 + [0.0] * 9
    outcomes = [0] * 18
    outcomes[-9:] = [1] * 9
    r = alarm_runs(probs, outcomes, 0.6)
    assert not r.hit and r.false_alarms == 1 and r.lead_min is None
    assert (r.alarm_entries, r.true_alarm_entries) == (6, 0)


def test_alarm_started_early_and_lasting_to_arrival_is_one_hit() -> None:
    probs = [0.0, 0.0] + [0.8] * 10
    outcomes = [0] * 4 + [1] * 8
    r = alarm_runs(probs, outcomes, 0.6)
    assert r.hit and r.false_alarms == 0 and r.lead_min == 100


def test_hysteresis_keeps_the_run_alive() -> None:
    probs = [0.7, 0.57, 0.7, 0.7]  # 0.57 = threshold - 0.03
    outcomes = [0, 0, 1, 1]
    r = alarm_runs(probs, outcomes, 0.6)
    assert r.hit and r.false_alarms == 0 and r.lead_min == 40
    # a drop below threshold - 0.05 ends the run: first one is a false alarm
    r = alarm_runs([0.7, 0.5, 0.7, 0.7], outcomes, 0.6)
    assert r.hit and r.false_alarms == 1
    # hysteresis never starts a run
    assert not alarm_runs([0.57] * 4, outcomes, 0.6).hit


def test_always_on_alarm_is_visible_in_entries() -> None:
    outcomes = [0] * 8 + [1] * 9
    r = alarm_runs([1.0] * 17, outcomes, 0.6)
    assert r.hit and r.false_alarms == 0
    assert r.alarm_entries == 17 and r.true_alarm_entries == 9


def test_trip_and_excluded_yield_no_record() -> None:
    store = _store()
    store.add(_ep(40, 60, "x"))
    store.add(_ep(41, 60 * 40, "t"))
    records = replay_scores(store, _habit, HORIZON)
    assert len(records) == len(store.routine()) == 13


def test_score_episode_matches_hand_computation() -> None:
    hist = [_ep(0, 120)]
    ep = _ep(1, 45)  # landmarks at 10, 20, 30, 40 min; all within 90 min of return
    rec = score_episode(hist, ep, lambda h, left, now: 0.5, None, HORIZON)
    assert rec.n == 4 and rec.habit_brier == pytest.approx(4 * 0.25) and rec.served is None
    base = DurationOnly(horizon_min=HORIZON)
    from hrp_core.scoring import to_absence

    h = (to_absence(hist[0]),)
    expect = sum(
        (base(h, ep.left_at, ep.left_at + timedelta(minutes=m)) - 1) ** 2 for m in (10, 20, 30, 40)
    )
    assert rec.base_brier == pytest.approx(expect)
    with_served = score_episode(
        hist, ep, lambda h, left, now: 0.5, encode_served([0.5] * 4), HORIZON
    )
    assert with_served.served == bytes([100] * 4)


def test_replay_is_deterministic_and_equals_incremental() -> None:
    store = _store()
    first = replay_scores(store, _habit, HORIZON)
    assert first == replay_scores(store, _habit, HORIZON)
    incremental: list = []
    growing = EpisodeStore()
    for ep in store.routine():
        growing.add(ep)
        incremental.append(replay_scores(growing, _habit, HORIZON)[-1])
    assert incremental == first
    # history is the routine episodes that ended before the departure, as a tuple
    seen: list = []

    def spy(history, left_at, now) -> float:
        assert isinstance(history, tuple)
        assert all(e.returned_at <= left_at for e in history)
        seen.append(len(history))
        return 0.5

    replay_scores(store, spy, HORIZON)
    assert seen and max(seen) == len(store.routine()) - 1

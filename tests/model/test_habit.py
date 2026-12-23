"""The habit distribution: the fixed-share ensemble of the nine experts (spec §4.4)."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from hrp_core.ensemble import Ensemble
from hrp_core.experts import EXPERTS, Situation, prepare, residuals
from hrp_core.habit import EnsembleHabit, Habit, expert_losses, to_episodes
from hrp_core.scoring import landmarks, to_absence
from hrp_core.survival import GRID, from_residuals, long_tail
from hrp_core.types import Episode

TZ = UTC
EQUAL = [1.0 / len(EXPERTS)] * len(EXPERTS)


def _history(n: int = 80, seed: int = 3) -> list[Episode]:
    rng = random.Random(seed)
    day0 = datetime(2026, 3, 2, tzinfo=TZ)
    out = []
    for i in range(n):
        day = day0 + timedelta(days=i)
        left = day + timedelta(minutes=rng.gauss(8 * 60, 40))
        back = left + timedelta(minutes=rng.choice((rng.gauss(570, 30), rng.uniform(30, 200))))
        dtype = "r" if day.weekday() >= 5 else "w"
        out.append(Episode(left, back, "e", dtype, "l"))
    trip_left = day0 + timedelta(days=n + 1, hours=9)
    out.append(Episode(trip_left, trip_left + timedelta(days=3), "t", "w", "l"))
    return out


def _situation(history: list[Episode], minutes: float, tod: float = 8 * 60) -> Situation:
    last = max(e.returned_at for e in history)
    left = (last + timedelta(days=1)).replace(hour=0, minute=0, second=0) + timedelta(minutes=tod)
    return Situation(left, left + timedelta(minutes=minutes), "w")


def _reference(history: list[Episode], s: Situation, weights: list[float]) -> list[float]:
    """Sum of w_k x from_residuals(expert k) on the grid (no binning)."""
    prepared = prepare(history, None, TZ)
    tail = long_tail(prepared, s)
    dists = [from_residuals(residuals(e, prepared, s), tail) for e in EXPERTS]
    return [
        sum(w * d.values[i] for w, d in zip(weights, dists, strict=True)) for i in range(len(GRID))
    ]


@pytest.mark.parametrize("minutes", [10, 95, 300, 700, 2000])
def test_distribution_is_the_weighted_mix_of_the_experts(minutes: float) -> None:
    history = _history()
    s = _situation(history, minutes)
    weights = [0.3, 0.05, 0.1, 0.05, 0.2, 0.05, 0.1, 0.05, 0.1]
    dist = Habit(history, TZ).distribution(s, weights)
    reference = _reference(history, s, weights)
    # residuals are binned on a grid relative to their smoothing width: <= 1e-3 off
    assert max(abs(a - b) for a, b in zip(dist.values, reference, strict=True)) < 1e-3
    assert dist.values[0] == 0.0
    assert all(b >= a for a, b in zip(dist.values, dist.values[1:], strict=False))


@pytest.mark.parametrize("minutes", [10, 95, 300, 700])
@pytest.mark.parametrize("horizon", [90.0, 45.0, 92.5])
def test_probability_equals_the_distribution_at_the_horizon(minutes: float, horizon: float) -> None:
    history = _history()
    s = _situation(history, minutes, tod=7 * 60 + 50)
    habit = Habit(history, TZ)
    weights = [0.02, 0.2, 0.1, 0.1, 0.1, 0.1, 0.2, 0.1, 0.08]
    expected = habit.distribution(s, weights).cdf(horizon)
    assert habit.probability(s, weights, horizon) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("minutes", [10, 300, 2000])
def test_expert_probabilities_are_the_unbinned_experts(minutes: float) -> None:
    history = _history()
    s = _situation(history, minutes)
    prepared = prepare(history, None, TZ)
    tail = long_tail(prepared, s)
    expected = [from_residuals(residuals(e, prepared, s), tail).cdf(90.0) for e in EXPERTS]
    got = Habit(history, TZ).expert_probabilities(s, 90.0)
    assert got == pytest.approx(expected, abs=1e-12)


def test_empty_history_is_the_cold_start_tail() -> None:
    left = datetime(2026, 3, 2, 8, tzinfo=TZ)
    s = Situation(left, left + timedelta(minutes=40), "w")
    habit = Habit([], TZ)
    tail = long_tail(prepare([], None, TZ), s)
    dist = habit.distribution(s, EQUAL)
    assert dist.values == pytest.approx(tail.values, abs=1e-12)
    assert habit.probability(s, EQUAL, 90.0) == pytest.approx(tail.cdf(90.0), abs=1e-12)


def test_expert_losses_are_the_mean_log_loss_over_the_landmarks() -> None:
    history = _history()
    left = max(e.returned_at for e in history) + timedelta(hours=10)
    episode = Episode(left, left + timedelta(minutes=125), "e", "w", "l")
    losses, n = expert_losses(Habit(history, TZ), episode, 90.0)
    marks = landmarks(episode.left_at, episode.returned_at)
    assert n == len(marks) == 12
    habit = Habit(history, TZ)
    expected = []
    for k in range(len(EXPERTS)):
        total = 0.0
        for t in marks:
            p = habit.expert_probabilities(Situation(left, t, "w"), 90.0)[k]
            p = min(max(p, 1e-4), 1 - 1e-4)
            y = (episode.returned_at - t) <= timedelta(minutes=90)
            total -= math.log(p if y else 1 - p)
        expected.append(total / n)
    assert losses == pytest.approx(expected, rel=1e-12)


def test_expert_losses_of_an_absence_without_landmarks() -> None:
    left = datetime(2026, 3, 2, 8, tzinfo=TZ)
    episode = Episode(left, left + timedelta(minutes=9), "e", "w", "l")
    assert expert_losses(Habit([], TZ), episode, 90.0) == ([], 0)


def test_ensemble_habit_predictor_matches_the_habit_model() -> None:
    history = _history()
    absences = tuple(to_absence(e, TZ) for e in history)
    weights = Ensemble(EQUAL)
    predictor = EnsembleHabit(tz=TZ, horizon_min=90.0, weights=weights.weights)
    s = _situation(history, 200)
    expected = Habit(history, TZ).probability(s, EQUAL, 90.0)
    assert predictor(absences, s.left_at, s.now) == pytest.approx(expected, abs=1e-12)


def test_absence_round_trip_keeps_kind_and_day_type() -> None:
    history = _history()
    # a holiday Wednesday is a rest day: the flag survives the AbsenceEpisode adapter
    hol = history[2]
    history[2] = Episode(hol.left_at, hol.returned_at, "e", "r", "l")
    back = to_episodes([to_absence(e, TZ) for e in history], TZ, trip_hours=36.0)
    assert [(e.left_at, e.returned_at, e.kind, e.day_type) for e in back] == [
        (e.left_at, e.returned_at, e.kind, e.day_type) for e in history
    ]


def test_expert_probabilities_smooth_each_residual_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """M2 (Phase 3 review): the nine experts share their residuals, so each residual is
    smoothed once per grid point, not once per expert (the close's ``_learn`` cost)."""
    import hrp_core.survival as survival

    history = _history()
    s = _situation(history, 30)
    habit = Habit(history, TZ)
    habit.expert_probabilities(s, 90.0)  # warm the tail cache
    calls = 0
    real = survival._phi

    def counting(x: float) -> float:
        nonlocal calls
        calls += 1
        return real(x)

    monkeypatch.setattr(survival, "_phi", counting)
    prepared = prepare(history, None, TZ)
    i = survival.bisect.bisect_right(GRID, 90.0)
    for expert in (EXPERTS[2], EXPERTS[6]):  # every departure / clock residual, once
        pairs = residuals(expert, prepared, s)
        survival._residual_cdf_at(pairs, i - 1)
        survival._residual_cdf_at(pairs, i)
    once = calls
    calls = 0
    habit.expert_probabilities(s, 90.0)
    assert once > 0
    assert calls <= once, (calls, once)

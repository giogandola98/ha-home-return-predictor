"""Fixed-share ensemble of the nine experts (spec §4.4)."""

from __future__ import annotations

import math

import pytest

from hrp_core.ensemble import ALPHA, ETA, Ensemble
from hrp_core.experts import EXPERTS
from hrp_core.survival import GRID, Distribution

K = len(EXPERTS)


def _equal() -> Ensemble:
    return Ensemble([1.0 / K] * K)


def _losses(good: int, good_loss: float, other: float) -> list[float]:
    return [good_loss if i == good else other for i in range(K)]


def test_constants_are_the_spec_values() -> None:
    assert (ETA, ALPHA, K) == (1.0, 0.03, 9)


def test_weights_sum_to_one_and_keep_the_floor() -> None:
    e = _equal()
    for _ in range(200):
        e.update(_losses(0, 0.0, 5.0), 12)
        assert sum(e.weights) == pytest.approx(1.0)
        assert min(e.weights) >= ALPHA / K - 1e-12


def test_update_follows_the_rule() -> None:
    e = _equal()
    losses = [0.1 * i for i in range(K)]
    e.update(losses, 9)
    raw = [math.exp(-ETA * x * 3 / 3) / K for x in losses]
    tot = sum(raw)
    want = [(1 - ALPHA) * r / tot + ALPHA / K for r in raw]
    assert e.weights == pytest.approx(want)


def test_good_expert_takes_the_weight() -> None:
    e = _equal()
    for _ in range(30):
        e.update(_losses(3, 0.0, 0.7), 9)
    assert e.weights[3] > 0.6


def test_a_good_expert_gone_bad_is_dropped() -> None:
    e = _equal()
    for _ in range(30):
        e.update(_losses(3, 0.0, 0.7), 9)
    for _ in range(30):
        e.update(_losses(3, 0.7, 0.0), 9)
    assert e.weights[3] < 0.2


def test_replaying_the_same_episodes_is_deterministic() -> None:
    eps = [(_losses(i % K, 0.1, 0.6), 3 + i) for i in range(40)]
    a, b = _equal(), _equal()
    for losses, n in eps:
        a.update(losses, n)
    for losses, n in eps:
        b.update(losses, n)
    assert a.weights == b.weights


def test_combine_is_the_weighted_mean() -> None:
    dists = [Distribution(tuple(min(x / (60.0 * (i + 1)), 1.0) for x in GRID)) for i in range(K)]
    e = _equal()
    e.update(_losses(0, 0.0, 1.0), 9)
    mix = e.combine(dists)
    want = sum(w * d.cdf(120) for w, d in zip(e.weights, dists, strict=True))
    assert mix.cdf(120) == pytest.approx(want)
    with pytest.raises(ValueError):
        e.combine(dists[:-1])


def test_bad_weights_are_rejected() -> None:
    with pytest.raises(ValueError):
        Ensemble([])
    with pytest.raises(ValueError):
        Ensemble([0.5, 0.2])
    with pytest.raises(ValueError):
        _equal().update([0.0] * (K - 1), 3)
    with pytest.raises(ValueError):
        _equal().update([0.0] * K, 0)

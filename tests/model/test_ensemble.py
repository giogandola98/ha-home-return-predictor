"""Fixed-share ensemble of the nine experts (spec §4.4)."""

from __future__ import annotations

import math

import pytest

from hrp_core.ensemble import ALPHA, ETA, MAX_LOSS, Ensemble
from hrp_core.experts import EXPERTS
from hrp_core.survival import GRID, Distribution

K = len(EXPERTS)


def _equal() -> Ensemble:
    return Ensemble([1.0 / K] * K)


def _losses(good: int, good_loss: float, other: float) -> list[float]:
    return [good_loss if i == good else other for i in range(K)]


def test_constants_are_the_spec_values() -> None:
    assert (ETA, ALPHA, K) == (2.0, 0.03, 9)  # eta 2: Task 13 ruling


def test_weights_sum_to_one_and_keep_the_floor() -> None:
    e = _equal()
    for _ in range(200):
        e.update(_losses(0, 0.0, 5.0), 12)
        assert sum(e.weights) == pytest.approx(1.0)
        assert min(e.weights) >= ALPHA / K - 1e-12


def test_update_follows_the_rule() -> None:
    e = _equal()
    losses = [0.1 * i for i in range(K)]
    e.update(losses, 16)
    raw = [math.exp(-ETA * x * 4 / 3) / K for x in losses]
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


def test_non_finite_and_negative_losses_are_sanitised() -> None:
    e = _equal()
    e.update([math.nan, math.inf, -math.inf, -1.0, 0.0, 0.1, 0.2, 0.3, 0.4], 9)
    assert all(math.isfinite(w) for w in e.weights)
    assert sum(e.weights) == pytest.approx(1.0)
    assert min(e.weights) >= ALPHA / K - 1e-12
    assert e.weights[3] > e.weights[0]  # negative -> 0 beats NaN -> MAX_LOSS
    assert e.weights[0] == pytest.approx(e.weights[1]) == pytest.approx(e.weights[2])


def test_clean_update_after_a_bad_one_is_normal() -> None:
    bad, ref = _equal(), _equal()
    bad.update([math.nan] * K, 9)
    assert bad.weights == pytest.approx([1.0 / K] * K)
    bad.update(_losses(2, 0.0, 0.7), 9)
    ref.update(_losses(2, 0.0, 0.7), 9)
    assert bad.weights == pytest.approx(ref.weights)


def test_update_is_shift_invariant() -> None:
    losses = [0.1 * i for i in range(K)]
    a, b = _equal(), _equal()
    a.update(losses, 9)
    b.update([x + 10.0 for x in losses], 9)
    assert MAX_LOSS == 20.0
    assert b.weights == pytest.approx(a.weights)


def test_large_losses_do_not_restart_to_equal_shares() -> None:
    e = _equal()
    e.update([20.0] * 8 + [19.0], 10**6)  # exp(-20*333) underflows without the shift
    assert e.weights[8] > 0.9


# --- persistence (Task 13: validated from_dict) ---
def test_round_trip_through_the_store_block() -> None:
    ens = Ensemble.equal(K)
    ens.update([0.1, 0.9, 0.3, 0.2, 0.5, 0.4, 0.6, 0.7, 0.8], 12)
    again = Ensemble.from_dict(ens.to_dict(), K)
    assert again.weights == ens.weights
    assert Ensemble.equal(K).weights == [1.0 / K] * K


@pytest.mark.parametrize(
    "block",
    [
        None,
        {},
        {"w": "0.1"},
        {"w": [1.0 / 8] * 8},  # another number of experts
        {"w": [1.0 / K] * (K - 1) + [True]},
        {"w": [1.0 / K] * (K - 1) + ["x"]},
        {"w": [0.5, 0.5] + [0.0] * (K - 2)},  # below the fixed-share floor
        {"w": [0.2] * K},  # does not sum to 1
        {"w": [math.nan] + [1.0 / K] * (K - 1)},
    ],
)
def test_from_dict_rejects_invalid_weights(block: object) -> None:
    with pytest.raises(ValueError):
        Ensemble.from_dict(block, K)


def test_from_dict_accepts_the_floor_exactly() -> None:
    floor = ALPHA / K
    w = [floor] * (K - 1) + [1.0 - floor * (K - 1)]
    assert Ensemble.from_dict({"w": w}, K).weights == w

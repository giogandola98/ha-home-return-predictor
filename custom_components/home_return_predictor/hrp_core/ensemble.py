"""Fixed-share ensemble of the habit experts (spec §4.4).

``F = sum_k w_k F_k``. Weights start equal. When a routine absence closes, each expert's
mean log loss ``l_k`` over that absence's ``n`` landmarks updates
``w_k <- w_k * exp(-ETA * l_k * sqrt(n) / 3)``; the weights are normalised and then
mixed with the uniform share, ``w <- (1 - ALPHA) w + ALPHA / K`` (Herbster & Warmuth
1998), so every expert stays revivable after a change of life. Pure arithmetic and
deterministic: replaying the same episodes gives the same weights.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .survival import Distribution

ETA = 2.0  # spec said 1; 2 adopted in Task 13 (A1 on 3 seeds, A2, A3, A8 better)
ALPHA = 0.03
MAX_LOSS = 20.0  # cap on one expert's mean log loss; NaN and infinities count as the cap


def _clean(loss: float) -> float:
    """Clamp to [0, MAX_LOSS]; NaN and +-inf count as MAX_LOSS, negatives as 0."""
    if not math.isfinite(loss):
        return MAX_LOSS
    return min(max(loss, 0.0), MAX_LOSS)


class Ensemble:
    """Mutable weights of ``K`` experts, updated per closed absence."""

    def __init__(self, weights: Sequence[float]) -> None:
        w = [float(x) for x in weights]
        if not w or any(x < 0 or not math.isfinite(x) for x in w) or abs(sum(w) - 1.0) > 1e-6:
            raise ValueError("weights must be a non-empty, non-negative list summing to 1")
        self.weights: list[float] = w

    def combine(self, dists: Sequence[Distribution]) -> Distribution:
        """Weighted mean of one distribution per expert."""
        if len(dists) != len(self.weights):
            raise ValueError("one distribution per expert")
        return dists[0].mix(dists[1:], self.weights)

    def update(self, losses: Sequence[float], n: int) -> None:
        """Apply the §4.4 rule: ``losses`` are the mean log losses, ``n`` the landmarks."""
        if len(losses) != len(self.weights):
            raise ValueError("one loss per expert")
        if n < 1:
            raise ValueError("an absence needs at least one landmark")
        clean = [_clean(x) for x in losses]
        low = min(clean)  # shift: only differences matter, and exp() must not underflow
        scale = ETA * math.sqrt(n) / 3.0
        raw = [w * math.exp(-scale * (x - low)) for w, x in zip(self.weights, clean, strict=True)]
        total = sum(raw)
        if total <= 0:  # every weight underflowed: restart from equal shares
            raw, total = [1.0] * len(raw), float(len(raw))
        k = len(raw)
        self.weights = [(1 - ALPHA) * r / total + ALPHA / k for r in raw]

    @classmethod
    def equal(cls, k: int) -> Ensemble:
        """``k`` experts at equal shares (the cold start)."""
        return cls([1.0 / k] * k)

    def to_dict(self) -> dict[str, Any]:
        """``{"w": [...]}`` (JSON-safe), the ``ensemble`` block of the store."""
        return {"w": list(self.weights)}

    @classmethod
    def from_dict(cls, data: Any, k: int) -> Ensemble:
        """Restore :meth:`to_dict` output; ValueError unless it is a valid state.

        Valid: exactly ``k`` finite numbers, each at least the fixed-share floor
        ``ALPHA / k``, summing to 1 (within 1e-6). Anything else (another number of
        experts, a hand-edited or corrupt block) raises: the caller starts over from
        equal shares.
        """
        weights = data.get("w") if isinstance(data, dict) else None
        if not isinstance(weights, list) or len(weights) != k:
            raise ValueError(f"ensemble weights: expected a list of {k}")
        if any(isinstance(w, bool) or not isinstance(w, int | float) for w in weights):
            raise ValueError("ensemble weights: not numbers")
        values = [float(w) for w in weights]
        floor = ALPHA / k
        if any(not math.isfinite(w) or w < floor * (1 - 1e-9) for w in values):
            raise ValueError(f"ensemble weights: a weight is below the floor {floor:.6f}")
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError("ensemble weights: they do not sum to 1")
        return cls(values)

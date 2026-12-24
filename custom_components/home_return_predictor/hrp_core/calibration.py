"""Per-person timing calibration of the arrival distribution (Task 16b).

The habit distribution can run early, late, too wide or too narrow for a person. This
module learns a monotone map ``G`` of the CDF, ``F_cal(x) = G(F(x))``, from the
probability integral transform (PIT) of past arrivals: at each landmark ``t`` of a
closed, scored absence, ``u = F_t(arrival - t)`` under the habit distribution as it
stood then (the record is scored with the history before the departure: no
look-ahead). A calibrated person has uniform PITs, and the coverage of a level
``tau`` (the share of arrivals before the published ``q_tau``) is ``P(u < tau)``.

The map (``Calibration``):

- knots at the PIT quantiles ``Q(tau_j)`` of ``LEVELS`` (q25, q50, q75), mapped to
  ``tau_j``: then the calibrated ``q_tau`` is the raw quantile at level ``Q(tau)``
  and its coverage is ``tau`` (landmark-weighted quantiles, as the coverage counts);
- shrunk twice towards the identity (``Q(tau) = tau``): the share of a knot's
  coverage gap ``|P(u < tau) - tau|`` within ``NOISE_Z`` cluster-robust standard
  errors (the absences are the clusters) is dropped, and what is left is weighted by
  ``min(1, absences / FULL_WEIGHT_ABSENCES)`` (full weight at 20 scored absences);
- piecewise linear in logit-logit coordinates between the knots, extended with the
  end segments' slopes (``G(0) = 0``, ``G(1) = 1``); the slopes are bounded to
  ``[SLOPE_MIN, SLOPE_MAX]``, so ``G`` is bounded and strictly monotone.

``ENABLED`` (off by default) switches the map on; off it is the identity, and the PIT
bytes are still scored and stored, so switching it on needs no replay of the scores
(it is still its own task: see ``ENABLED``). It ships off
because on the private real-data check it did not clear the "no worse anywhere" bar:
the house Brier improved, the pooled per-person Brier did not (by less than its
reporting precision). A pure function of the PIT bytes of the score records: a reset,
an exclusion and an inclusion act on it exactly as they act on the records. Standard
library only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .survival import Distribution, _monotone

__all__ = [
    "ENABLED",
    "FULL_WEIGHT_ABSENCES",
    "IDENTITY",
    "LEVELS",
    "Calibration",
    "decode_pit",
    "encode_pit",
    "fit_calibration",
]

# Off (see the module docstring). Switching it on is its own task, not a flip of this
# line: the GPS cell intercepts were learnt against the raw habit offsets and need a
# re-baseline (or a settle period), and CAL and A5 must be rerun with the map served.
ENABLED = False
LEVELS: tuple[float, ...] = (0.25, 0.5, 0.75)
FULL_WEIGHT_ABSENCES = 20
NOISE_Z = 2.0
PIT_SCALE = 200  # PIT byte = round(u * 200), 0..200 (the served-bytes scale)
SLOPE_MIN, SLOPE_MAX = 0.25, 4.0  # bounds of the logit-logit slopes of G


def encode_pit(values: Iterable[float]) -> bytes:
    """One byte per landmark: ``round(u * 200)``, clamped to 0..200."""
    return bytes(min(max(round(u * PIT_SCALE), 0), PIT_SCALE) for u in values)


def decode_pit(data: bytes) -> list[float]:
    return [b / PIT_SCALE for b in data]


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _segment(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Piecewise linear through ``(xs, ys)``, extended with the end slopes."""
    j = 0
    while j < len(xs) - 2 and x > xs[j + 1]:
        j += 1
    slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])
    return ys[j] + slope * (x - xs[j])


@dataclass(frozen=True)
class Calibration:
    """The map ``G`` (module docstring) and what it was learnt from.

    ``knots`` are the raw CDF levels mapped to ``levels``; equal: the identity.
    """

    levels: tuple[float, ...] = LEVELS
    knots: tuple[float, ...] = LEVELS
    absences: int = 0  # scored absences with PIT bytes
    landmarks: int = 0
    weight: float = 0.0  # min(1, absences / FULL_WEIGHT_ABSENCES)
    observed: tuple[float | None, ...] = (None,) * len(LEVELS)  # raw coverage per level
    _xs: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _ys: tuple[float, ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_xs", tuple(_logit(k) for k in self.knots))
        object.__setattr__(self, "_ys", tuple(_logit(t) for t in self.levels))

    @property
    def is_identity(self) -> bool:
        return self.knots == self.levels

    def __call__(self, u: float) -> float:
        """``G(u)``: the calibrated CDF value of a raw CDF value ``u``."""
        if self.is_identity or u <= 0.0 or u >= 1.0:
            return min(max(u, 0.0), 1.0)
        return _sigmoid(_segment(_logit(u), self._xs, self._ys))

    def inverse(self, p: float) -> float:
        """``G^-1(p)``: the raw CDF level that ``G`` maps to ``p``."""
        if self.is_identity or p <= 0.0 or p >= 1.0:
            return min(max(p, 0.0), 1.0)
        return _sigmoid(_segment(_logit(p), self._ys, self._xs))

    def apply(self, dist: Distribution) -> Distribution:
        """``G(F)`` on the grid (``dist`` itself for the identity)."""
        if self.is_identity:
            return dist
        return Distribution(_monotone([self(v) for v in dist.values]))

    def max_deviation(self, steps: int = 200) -> float:
        """``max |G(u) - u|`` over ``u = i / steps``."""
        return max(abs(self(i / steps) - i / steps) for i in range(steps + 1))

    def as_dict(self) -> dict[str, Any]:
        """Diagnostics: the knots, the raw coverage and the shrinkage."""
        return {
            "enabled": ENABLED,
            "levels": list(self.levels),
            "knots": [round(k, 4) for k in self.knots],
            "observed_coverage": [round(v, 4) if v is not None else None for v in self.observed],
            "absences": self.absences,
            "landmarks": self.landmarks,
            "weight": round(self.weight, 3),
            "max_deviation": round(self.max_deviation(), 4),
        }


IDENTITY = Calibration()


def _coverage(pits: Sequence[bytes], level: float) -> tuple[float, float]:
    """Landmark-weighted ``P(u < level)`` (ties half) and its cluster-robust s.e."""
    k = level * PIT_SCALE
    per: list[tuple[float, int]] = []
    hits = 0.0
    total = 0
    for data in pits:
        h = sum(1.0 if b < k else 0.5 if b == k else 0.0 for b in data)
        per.append((h, len(data)))
        hits += h
        total += len(data)
    c = hits / total
    var = sum((h - c * n) ** 2 for h, n in per) / (total * total)
    return c, math.sqrt(var)


def _quantile(counts: Sequence[int], total: int, level: float) -> float:
    """The PIT quantile at ``level``; a byte ``b`` spreads evenly over
    ``[b - 0.5, b + 0.5] / PIT_SCALE`` (clamped to [0, 1])."""
    target = level * total
    acc = 0.0
    for b, n in enumerate(counts):
        if n and acc + n >= target:
            lo, hi = max(b - 0.5, 0.0), min(b + 0.5, float(PIT_SCALE))
            return (lo + (hi - lo) * (target - acc) / n) / PIT_SCALE
        acc += n
    return 1.0


def _bounded(knots: Sequence[float], levels: Sequence[float]) -> tuple[float, ...]:
    """The knots with the logit-logit slopes to ``levels`` bounded to
    ``[SLOPE_MIN, SLOPE_MAX]``, from the middle knot out (strictly increasing)."""
    edge = 1e-4
    xs = [_logit(min(max(k, edge), 1.0 - edge)) for k in knots]
    ys = [_logit(t) for t in levels]
    mid = len(xs) // 2
    for j in range(mid + 1, len(xs)):
        dy = ys[j] - ys[j - 1]
        xs[j] = xs[j - 1] + min(max(xs[j] - xs[j - 1], dy / SLOPE_MAX), dy / SLOPE_MIN)
    for j in range(mid - 1, -1, -1):
        dy = ys[j + 1] - ys[j]
        xs[j] = xs[j + 1] - min(max(xs[j + 1] - xs[j], dy / SLOPE_MAX), dy / SLOPE_MIN)
    return tuple(_sigmoid(x) for x in xs)


def fit_calibration(pits: Iterable[bytes | None], *, enabled: bool | None = None) -> Calibration:
    """The calibration learnt from the PIT bytes of scored absences (None, b"": none).

    ``enabled`` overrides ``ENABLED`` (the evaluation measures the map while it is off).
    """
    data = [p for p in pits if p]
    landmarks = sum(map(len, data))
    if not (ENABLED if enabled is None else enabled) or not data:
        return Calibration(absences=len(data), landmarks=landmarks)
    weight = min(1.0, len(data) / FULL_WEIGHT_ABSENCES)
    counts = [0] * (PIT_SCALE + 1)
    for p in data:
        for b in p:
            counts[b] += 1
    observed: list[float] = []
    knots: list[float] = []
    for level in LEVELS:
        c, se = _coverage(data, level)
        observed.append(c)
        gap = abs(c - level)
        kept = max(gap - NOISE_Z * se, 0.0) / gap if gap > 0 else 0.0
        q = _quantile(counts, landmarks, level)
        knots.append(level + weight * kept * (q - level))
    if all(abs(k - t) < 1e-9 for k, t in zip(knots, LEVELS, strict=True)):
        out = LEVELS
    else:
        out = _bounded(knots, LEVELS)
    return Calibration(LEVELS, out, len(data), landmarks, weight, tuple(observed))

"""GPS calibration of one person: 8 cells, offset-logistic intercepts (spec §4.6).

Cells are motion {approach, still, receding, silent} x band {near <= 15 km, far}
(``cell_of``). Each cell holds one number ``b``, the intercept of a logistic model with
the habit probability as offset, ``P(return <= H) = sigmoid(logit p_habit + b)``
(``CellCalibration``, ``posterior``), learnt from the last 200 observations
``(logit p_habit, outcome)`` of the cell. It replaces the 0.4.1 LR counts (Phase 4).

``GpsCalibration`` keeps the observation rules of 0.4.1:

- the first time a cell is seen in an absence (still / receding / silent) or in an
  approach segment (approach cells) it becomes a pending observation with the habit
  offset then in force, scored "returned within the horizon" at the arrival or "not"
  once the horizon elapsed;
- nothing is observed past ``trip_hours`` into an absence (a trip is not the daily
  routine the calibration learns from), nor farther than the straight-line bound lets
  the person be home within the horizon (the outcome is known: holiday driving, A11);
- ``warm_samples`` + ``relearn`` re-learn the cells from recorded fixes over the
  stored absences (the offsets in between come from the habits, off the lock).

Persisted as ``{"cells": {cell: {"z": [...], "o": [...]}}, "pending": [...],
"segments": {...}}``. 0.6.0 reads this block as LR counts at their defaults (no ``lr``)
and skips the 4-field pending rows; this build reads a 0.6.0 block (``lr``, no
``cells``) as default cells, to be warmed from the recorder. Standard library only.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

from .base import PositionFix
from .episodes import minutes_between, to_utc
from .evidence import (
    EXTENDED_WINDOW_FACTOR,
    NEAR_DISTANCE_M,
    PRIOR_CLAMP,
    CalibrationSegments,
    PendingObservation,
    clamp,
    compute_evidence,
    decode_pending,
    encode_pending,
    logit,
    min_travel_minutes,
    resolve_pending,
    sigmoid,
)

# A recorded observation without its habit offset: (cell, left_at, ts, returned).
WarmSample = tuple[str, datetime, datetime, bool]


class GpsCalibration:
    """Cell intercepts, pending observations and approach segments of one person."""

    def __init__(self) -> None:
        self.cells: dict[str, CellCalibration] = default_calibrations()
        self.pending: list[PendingObservation] = []
        self.segments = CalibrationSegments()
        # Live outcomes settled since ``warm_samples`` (None: no warm-up in flight):
        # observed again after :meth:`relearn` replaces the cells.
        self.since_sampling: list[tuple[str, float, bool]] | None = None

    def intercept(self, cell: str | None) -> float | None:
        """The cell's intercept ``b``; None without a cell."""
        return self.cells[cell].intercept() if cell in self.cells else None

    def likelihood_ratio(self, cell: str | None) -> float:
        """``exp(b)``: the odds factor of the cell (1.0 without one)."""
        b = self.intercept(cell)
        return math.exp(b) if b is not None else 1.0

    def has_observations(self) -> bool:
        return any(len(c) for c in self.cells.values())

    # ------------------------------------------------------------- observations
    def observe(
        self,
        *,
        now: datetime,
        left_at: datetime | None,
        key: str | None,
        z: float,
        horizon_minutes: float,
        trip_hours: float,
    ) -> bool:
        """Queue an observation of cell ``key`` with offset ``z`` at ``now``.

        Returns True when one was queued (see the module docstring for the rules).
        """
        now = to_utc(now)
        minutes_away = max(minutes_between(left_at, now), 0.0) if left_at else 0.0
        if minutes_away > trip_hours * 60.0:
            return False  # a trip: not the daily routine the calibration learns from
        if key not in self.cells or not math.isfinite(z):
            return False
        absence = left_at.isoformat() if left_at is not None else None
        if not self.segments.observe(now, key, absence, horizon_minutes):
            return False
        horizon_end = now + timedelta(minutes=horizon_minutes)
        self.pending.append(PendingObservation(now, key, horizon_end, z))
        return True

    def settle(self, *, arrival: datetime | None = None, now: datetime | None = None) -> int:
        """Resolve pending observations (``evidence.resolve_pending``); returns how many."""
        arrival = to_utc(arrival) if arrival is not None else None
        now = to_utc(now) if now is not None else None
        done, self.pending = resolve_pending(self.pending, arrival=arrival, now=now)
        for cell, z, returned in done:
            if cell in self.cells:
                self.cells[cell].observe(z, returned)
                if self.since_sampling is not None:
                    self.since_sampling.append((cell, z, returned))
        return len(done)

    def drop_stale(self, now: datetime) -> None:
        """At home: drop pending observations of unknown outcome (horizon passed)."""
        now = to_utc(now)
        self.pending = [o for o in self.pending if o.horizon_end >= now]

    def warm_samples(
        self,
        fixes: Sequence[PositionFix],
        absences: Iterable[tuple[datetime, datetime]],
        *,
        horizon_minutes: float,
        regression_window_minutes: float,
        max_fix_accuracy_m: float,
        trip_hours: float,
    ) -> list[WarmSample]:
        """The observations the recorded ``fixes`` yield over ``absences`` (cheap).

        ``absences`` are ``(left_at, returned_at)`` pairs (UTC); ``fixes`` sorted by time.
        Sampled as live (once per cell and segment, nothing past ``trip_hours`` or
        farther than the horizon allows). Their habit offsets are computed apart
        (``model.run_rescore``, outside the integration's locks); :meth:`relearn` then
        replaces the cells.
        """
        if self.since_sampling is None:
            self.since_sampling = []
        out: list[WarmSample] = []
        times = [to_utc(f.ts) for f in fixes]
        # fixes the regression may use, incl. the sparse-reporting fallback
        window = timedelta(minutes=EXTENDED_WINDOW_FACTOR * regression_window_minutes)
        trip = timedelta(hours=trip_hours)
        idx = 0
        segments = CalibrationSegments()
        for left_at, returned_at in sorted(absences):
            while idx < len(times) and times[idx] < left_at:
                idx += 1
            start = idx
            key = left_at.isoformat()
            j = idx
            while j < len(times) and times[j] < returned_at:
                if times[j] - left_at > trip:
                    j += 1  # as live: nothing observed past trip_hours
                    continue
                lo = start
                while lo < j and times[lo] < times[j] - window:
                    lo += 1
                start = lo
                ev = compute_evidence(
                    fixes[lo : j + 1], times[j], regression_window_minutes, max_fix_accuracy_m
                )
                cell = cell_of(ev.approach_class, ev.distance_m)
                travel = min_travel_minutes(ev.distance_m)
                if travel is not None and travel > horizon_minutes:
                    cell = None  # too far to be home within the horizon (as live, A11)
                if cell is not None and segments.observe(times[j], cell, key, horizon_minutes):
                    returned = minutes_between(times[j], returned_at) <= horizon_minutes
                    out.append((cell, left_at, times[j], returned))
                j += 1
            idx = j
        return out

    def relearn(self, observations: Iterable[tuple[str, float, bool]]) -> None:
        """Replace the cells by the defaults fitted on ``(cell, z, returned)``, then
        the live outcomes settled since the sampling (they are newer)."""
        self.cells = default_calibrations()
        for cell, z, returned in [*observations, *(self.since_sampling or ())]:
            if cell in self.cells:
                self.cells[cell].observe(z, returned)
        self.since_sampling = None

    # --------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe state: cells, pending observations, segments."""
        return {
            "cells": calibrations_to_dict(self.cells),
            "pending": encode_pending(self.pending),
            "segments": self.segments.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Any) -> GpsCalibration:
        """Restore :meth:`to_dict` output; unreadable parts start from defaults."""
        gps = cls()
        if not isinstance(data, dict):
            return gps
        gps.cells = calibrations_from_dict(data.get("cells"))
        gps.pending = [o for o in decode_pending(data.get("pending")) if o.cls in gps.cells]
        segments = data.get("segments")
        try:
            gps.segments = CalibrationSegments.from_dict(
                segments if isinstance(segments, dict) else {}
            )
        except (TypeError, ValueError, AttributeError):
            gps.segments = CalibrationSegments()
        return gps


def cells_readable(data: Any) -> bool:
    """True when ``data`` is a ``gps`` block with a ``cells`` mapping (this layout)."""
    return isinstance(data, dict) and isinstance(data.get("cells"), dict)


# ============================================================ Task 14: 8 GPS cells
# Motion {approach, still, receding, silent} x band {near <= NEAR_DISTANCE_M, far}.
# The speed sub-classes go: the speed already enters through the kinematic ETA.
MOTIONS: tuple[str, ...] = ("approach", "still", "receding", "silent")
BANDS: tuple[str, ...] = ("near", "far")
CELLS: tuple[str, ...] = tuple(f"{m}_{b}" for m in MOTIONS for b in BANDS)
# evidence.CLASS_NAMES (and the coarse names themselves) -> motion
_MOTION_OF: dict[str, str] = {
    "away_fast": "receding",
    "away": "receding",
    "receding": "receding",
    "still": "still",
    "approach_slow": "approach",
    "approach": "approach",
    "approach_fast": "approach",
    "silent": "silent",
}
# Default likelihood ratio per cell: the 0.4.1 DEFAULT_LR of the matching unsuffixed
# class (approach, still, away, silent), so the start equals today's behaviour.
CELL_DEFAULT_LR: dict[str, float] = {
    "approach_near": 8.0,
    "approach_far": 4.0,
    "still_near": 1.2,
    "still_far": 1.0,
    "receding_near": 0.8,
    "receding_far": 0.5,
    "silent_near": 2.0,
    "silent_far": 0.8,
}
BUFFER_SIZE = 200  # last observations kept per cell
INTERCEPT_BOUND = math.log(50.0)  # |b| <= ln 50
# b ~ N(b0, PRIOR_VARIANCE). Ruling (Task 14): 0.3, not the spec's literal N(b0, 1), which
# contradicts its own "one observation moves b by at most ~0.25" and A10 (<= 0.3). One
# observation moves b by < PRIOR_VARIANCE (worst case ~0.299, margin ~0.001: keep <= 0.3).
PRIOR_VARIANCE = 0.3
# Ruling C1 (Phase 4): A10 binds the moving and approach cells only. The silent cells
# carry no kinematic evidence and their default is a guess, so they keep the spec's
# N(b0, 1): one observation moves them by up to ~1 (real data: they need it).
SILENT_CELLS: tuple[str, ...] = ("silent_near", "silent_far")
SILENT_PRIOR_VARIANCE = 1.0
A10_CELLS: tuple[str, ...] = tuple(c for c in CELLS if c not in SILENT_CELLS)


def prior_variance(cell: str) -> float:
    """The prior variance of ``b`` for ``cell`` (``CellCalibration``)."""
    return SILENT_PRIOR_VARIANCE if cell in SILENT_CELLS else PRIOR_VARIANCE


_OFFSET_BOUND = math.log((1.0 - PRIOR_CLAMP) / PRIOR_CLAMP)  # habit clamp 0.02..0.98
_Z_DECIMALS = 4
_NEWTON_STEPS = 50
_NEWTON_TOL = 1e-10


def cell_of(motion: str | None, distance_m: float | None) -> str | None:
    """GPS cell of the evidence; None without any (no motion and no distance).

    ``motion`` is an ``evidence.CLASS_NAMES`` class (or a coarse motion name); None with a
    known distance is ``silent``. Without a distance the band is ``far`` (as the 0.4.1
    keys). An unknown motion or a non-finite distance gives None.
    """
    if distance_m is not None and not math.isfinite(distance_m):
        return None
    if motion is None:
        if distance_m is None:
            return None
        motion = "silent"
    coarse = _MOTION_OF.get(motion)
    if coarse is None:
        return None
    near = distance_m is not None and distance_m <= NEAR_DISTANCE_M
    return f"{coarse}_{'near' if near else 'far'}"


def _clamp(x: float, bound: float) -> float:
    return clamp(x, -bound, bound)


def habit_offset(p_habit: float) -> float:
    """The offset of the logistic model: logit of the habit probability clamped to 0.02..0.98."""
    return logit(clamp(p_habit, PRIOR_CLAMP, 1.0 - PRIOR_CLAMP))


def _finite_number(x: Any) -> bool:
    """A real, finite int/float (not bool); a huge int that overflows a float is not."""
    if not isinstance(x, int | float) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(float(x))
    except (OverflowError, ValueError, TypeError):
        return False


class CellCalibration:
    """Offset-logistic intercept of one cell: ``P(return <= H) = sigmoid(logit p_habit + b)``.

    ``b`` is the MAP estimate under ``b ~ N(b0, variance)`` (``prior_variance`` of the
    cell: PRIOR_VARIANCE, the silent cells SILENT_PRIOR_VARIANCE) on the last BUFFER_SIZE
    observations ``(logit p_habit, outcome)``, bounded to ``|b| <= ln 50``. The log
    posterior is strictly concave, so the bounded optimum is the clamped unconstrained one.
    """

    def __init__(self, b0: float, variance: float = PRIOR_VARIANCE) -> None:
        self.b0 = _clamp(float(b0), INTERCEPT_BOUND) if _finite_number(b0) else 0.0
        self.variance = float(variance)
        self._z: deque[float] = deque(maxlen=BUFFER_SIZE)
        self._o: deque[bool] = deque(maxlen=BUFFER_SIZE)
        self._b: float | None = None

    def observe(self, logit_prior: float, outcome: bool) -> None:
        """Add one observation; the offset is clamped to the habit clamp, non-finite ignored."""
        if not _finite_number(logit_prior):
            return
        # rounded as stored, so a restored cell fits exactly the same intercept
        self._z.append(round(_clamp(float(logit_prior), _OFFSET_BOUND), _Z_DECIMALS))
        self._o.append(bool(outcome))
        self._b = None

    def __len__(self) -> int:
        return len(self._z)

    def intercept(self) -> float:
        """The current intercept ``b`` (1-D Newton MAP, cached until the next observation)."""
        if self._b is None:
            self._b = self._fit()
        return self._b

    def _fit(self) -> float:
        b = self.b0
        if not self._z:
            return b
        data = list(zip(self._z, self._o, strict=True))
        for _ in range(_NEWTON_STEPS):
            grad = -(b - self.b0) / self.variance
            hess = 1.0 / self.variance
            for z, o in data:
                s = sigmoid(z + b)
                grad += (1.0 if o else 0.0) - s
                hess += s * (1.0 - s)
            step = grad / hess
            # beyond the bound, with the gradient pointing outward: the bound is the optimum
            nxt = b + step
            if abs(nxt) > INTERCEPT_BOUND + 1.0:
                nxt = math.copysign(INTERCEPT_BOUND + 1.0, nxt)
            if abs(nxt - b) < _NEWTON_TOL:
                b = nxt
                break
            b = nxt
        return _clamp(b, INTERCEPT_BOUND)

    # ------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, list[Any]]:
        """``{"z": [logit priors], "o": [0/1 outcomes]}`` (spec §4.3 layout)."""
        return {"z": list(self._z), "o": [1 if o else 0 for o in self._o]}

    @classmethod
    def from_dict(cls, data: Any, b0: float, variance: float = PRIOR_VARIANCE) -> CellCalibration:
        """Restore :meth:`to_dict` output; anything malformed gives the defaults (no data).

        A buffer longer than BUFFER_SIZE keeps its last BUFFER_SIZE observations.
        """
        cal = cls(b0, variance)
        if not isinstance(data, dict):
            return cal
        zs, os_ = data.get("z"), data.get("o")
        if not isinstance(zs, list) or not isinstance(os_, list) or len(zs) != len(os_):
            return cal
        if not all(_finite_number(z) for z in zs):
            return cal
        if not all(isinstance(o, int) and o in (0, 1) for o in os_):
            return cal
        for z, o in zip(zs[-BUFFER_SIZE:], os_[-BUFFER_SIZE:], strict=True):
            cal.observe(float(z), bool(o))
        return cal


def default_calibrations() -> dict[str, CellCalibration]:
    """One calibration per cell at ``b0 = ln(CELL_DEFAULT_LR)``."""
    return {
        cell: CellCalibration(math.log(CELL_DEFAULT_LR[cell]), prior_variance(cell))
        for cell in CELLS
    }


def calibrations_to_dict(cals: Mapping[str, CellCalibration]) -> dict[str, Any]:
    """The ``gps.cells`` block: one :meth:`CellCalibration.to_dict` per cell."""
    return {cell: cals[cell].to_dict() for cell in CELLS if cell in cals}


def calibrations_from_dict(data: Any) -> dict[str, CellCalibration]:
    """Restore the ``gps.cells`` block; a missing or corrupt cell starts from its default."""
    block = data if isinstance(data, dict) else {}
    return {
        cell: CellCalibration.from_dict(
            block.get(cell), math.log(CELL_DEFAULT_LR[cell]), prior_variance(cell)
        )
        for cell in CELLS
    }


def posterior(p_habit: float, cell: CellCalibration | None) -> float:
    """``sigmoid(logit p_habit + b)`` of the cell in force; the habit itself without one.

    Callers pass a finite ``p_habit``; a non-finite one is returned unchanged.
    """
    if cell is None or not math.isfinite(p_habit):
        return p_habit
    return sigmoid(habit_offset(p_habit) + cell.intercept())

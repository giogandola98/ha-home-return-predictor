"""GPS calibration state of one person: the 0.4.1 LR counts and their observations.

Phase 3 keeps the legacy likelihood ratio per evidence class (``evidence.LRCalibrator``,
14 classes) and applies it to the distribution (``pi`` in ``survival.apply_evidence``).
Task 14 replaces the counts with the per-cell offset-logistic intercepts; the
observation rules stay:

- the first time an evidence class is seen in an absence (still / away / silent) or
  in an approach segment (approach classes) it becomes a pending observation, scored
  "returned within the horizon" at the arrival or "not" once the horizon elapsed;
- nothing is observed past ``trip_hours`` into an absence (a trip is not the daily
  routine the calibration learns from);
- ``warm`` re-learns the counts from recorded fixes over the stored absences.

Persisted as ``{"lr": ..., "pending": ..., "segments": ...}`` (the 0.5.0 layout).
Standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any

from .base import PositionFix
from .episodes import minutes_between, to_utc
from .evidence import (
    EXTENDED_WINDOW_FACTOR,
    CalibrationSegments,
    LRCalibrator,
    PendingObservation,
    compute_evidence,
    decode_pending,
    encode_pending,
    evidence_key,
    resolve_pending,
)


class GpsCalibration:
    """LR counts, pending observations and approach segments of one person."""

    def __init__(self) -> None:
        self.calibrator = LRCalibrator()
        self.pending: list[PendingObservation] = []
        self.segments = CalibrationSegments()

    def likelihood_ratio(self, key: str | None) -> float:
        return self.calibrator.likelihood_ratio(key)

    def has_observations(self) -> bool:
        return self.calibrator.has_observations()

    # ------------------------------------------------------------- observations
    def observe(
        self,
        *,
        now: datetime,
        left_at: datetime | None,
        key: str | None,
        horizon_minutes: float,
        trip_hours: float,
    ) -> bool:
        """Queue an observation of ``key`` at ``now`` in the absence from ``left_at``.

        Returns True when one was queued (see the module docstring for the rules).
        """
        now = to_utc(now)
        minutes_away = max(minutes_between(left_at, now), 0.0) if left_at else 0.0
        if minutes_away > trip_hours * 60.0:
            return False  # a trip: not the daily routine the calibration learns from
        absence = left_at.isoformat() if left_at is not None else None
        if key is None or not self.segments.observe(now, key, absence, horizon_minutes):
            return False
        horizon_end = now + timedelta(minutes=horizon_minutes)
        self.pending.append(PendingObservation(now, key, horizon_end))
        return True

    def settle(self, *, arrival: datetime | None = None, now: datetime | None = None) -> int:
        """Resolve pending observations (``evidence.resolve_pending``); returns how many."""
        arrival = to_utc(arrival) if arrival is not None else None
        now = to_utc(now) if now is not None else None
        done, self.pending = resolve_pending(self.pending, arrival=arrival, now=now)
        for cls, returned in done:
            self.calibrator.update(cls, returned)
        return len(done)

    def drop_stale(self, now: datetime) -> None:
        """At home: drop pending observations of unknown outcome (horizon passed)."""
        now = to_utc(now)
        self.pending = [o for o in self.pending if o.horizon_end >= now]

    def warm(
        self,
        fixes: Sequence[PositionFix],
        absences: Iterable[tuple[datetime, datetime]],
        *,
        horizon_minutes: float,
        regression_window_minutes: float,
        max_fix_accuracy_m: float,
    ) -> None:
        """Calibrate the counts from scratch from historical fixes over ``absences``.

        ``absences`` are ``(left_at, returned_at)`` pairs (UTC); ``fixes`` sorted by time.
        """
        self.calibrator.reset()
        times = [to_utc(f.ts) for f in fixes]
        # fixes the regression may use, incl. the sparse-reporting fallback
        window = timedelta(minutes=EXTENDED_WINDOW_FACTOR * regression_window_minutes)
        idx = 0
        segments = CalibrationSegments()
        for left_at, returned_at in sorted(absences):
            while idx < len(times) and times[idx] < left_at:
                idx += 1
            start = idx
            key = left_at.isoformat()
            j = idx
            while j < len(times) and times[j] < returned_at:
                lo = start
                while lo < j and times[lo] < times[j] - window:
                    lo += 1
                start = lo
                ev = compute_evidence(
                    fixes[lo : j + 1], times[j], regression_window_minutes, max_fix_accuracy_m
                )
                cls = evidence_key(ev.approach_class, ev.distance_m)
                if cls is not None and segments.observe(times[j], cls, key, horizon_minutes):
                    returned = minutes_between(times[j], returned_at) <= horizon_minutes
                    self.calibrator.update(cls, returned)
                j += 1
            idx = j

    # --------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe state: LR counts, pending observations, segments."""
        return {
            "lr": self.calibrator.to_dict(),
            "pending": encode_pending(self.pending),
            "segments": self.segments.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Any) -> GpsCalibration:
        """Restore :meth:`to_dict` output; unreadable parts start from defaults."""
        gps = cls()
        if not isinstance(data, dict):
            return gps
        lr = data.get("lr")
        gps.calibrator = LRCalibrator.from_dict(lr) if isinstance(lr, dict) else LRCalibrator()
        gps.pending = decode_pending(data.get("pending"))
        segments = data.get("segments")
        try:
            gps.segments = CalibrationSegments.from_dict(
                segments if isinstance(segments, dict) else {}
            )
        except (TypeError, ValueError):
            gps.segments = CalibrationSegments()
        return gps

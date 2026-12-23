"""GPS evidence: distance, approach speed regression and self-calibrated LR."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .base import PositionFix
from .episodes import minutes_between

EARTH_RADIUS_M = 6_371_008.8
CLASS_NAMES: tuple[str, ...] = (
    "away_fast",
    "away",
    "still",
    "approach_slow",
    "approach",
    "approach_fast",
)
# Upper speed bound (km/h, positive = toward home) of each class, in order.
CLASS_UPPER_KMH: tuple[float, ...] = (-15.0, -3.0, 3.0, 15.0, 40.0, math.inf)
# Calibration keys: the motion class, or ``silent`` (too few fixes for a speed but a
# known distance), plus ``_near`` within NEAR_DISTANCE_M of home. On a real replay an
# approach within ~10 km ended in a return within 90 min ~9 times out of 10, from
# farther away ~4 out of 10; with no motion evidence 0.3-0.5 near home vs 0.05 far
# (the 15 km band scored best: Brier 0.149 -> 0.144, false alarms >2 h ahead / 6).
SILENT = "silent"
NEAR_SUFFIX = "_near"
NEAR_DISTANCE_M = 15_000.0  # ~20 min of door-to-door travel
DEFAULT_LR: dict[str, float] = {
    "away_fast": 0.25,
    "away": 0.5,
    "still": 1.0,
    "approach_slow": 1.8,
    "approach": 4.0,
    "approach_fast": 7.0,
    SILENT: 0.8,
    "away_fast_near": 0.5,
    "away_near": 0.8,
    "still_near": 1.2,
    "approach_slow_near": 3.0,
    "approach_near": 8.0,
    "approach_fast_near": 12.0,
    SILENT + NEAR_SUFFIX: 2.0,
}
EVIDENCE_KEYS: tuple[str, ...] = tuple(DEFAULT_LR)
LR_MIN = 0.05
LR_MAX = 50.0
CALIBRATION_PRIOR_STRENGTH = 8.0
CALIBRATION_PRIOR_VERSION = 2  # 1 (absent) = the 0.4.0 prior
MIN_FIXES = 3
MIN_SPAN_MINUTES = 2.0
DISTANCE_MAX_AGE_FACTOR = 3.0  # distance valid if last fix within 3 x window
# A phone on the move often reports only every ~5 min, so three fixes rarely fit in the
# regression window: the speed then falls back to the last MIN_FIXES fixes, as long as
# they span at most EXTENDED_WINDOW_FACTOR x window and the newest one is within the window.
EXTENDED_WINDOW_FACTOR = 2.0
# iPhones go silent while the phone does not move: the first fix after a silence of at
# least DEPARTURE_SILENCE_MINUTES that is DEPARTURE_MIN_DISPLACEMENT_M (or the two fixes'
# accuracy, if larger) closer to home than the last fix before it means "left, heading
# home" long before three fixes allow a regression.
DEPARTURE_SILENCE_MINUTES = 20.0
DEPARTURE_MIN_DISPLACEMENT_M = 500.0
DEFAULT_ACCURACY_M = 30.0

MIN_WEIGHT_ACCURACY_M = 10.0
# Each calibration observation shrinks the learnt part of the counts (count - default
# pseudo-count) by this factor: habits and phones change, ~200 observations of memory.
LR_COUNT_DECAY = 0.995


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def classify_speed(speed_kmh: float) -> str:
    """Map approach speed (km/h, >0 toward home) to a class name."""
    for name, upper in zip(CLASS_NAMES, CLASS_UPPER_KMH, strict=True):
        if speed_kmh < upper:
            return name
    return CLASS_NAMES[-1]


@dataclass(frozen=True)
class Evidence:
    """Summary of recent GPS fixes."""

    speed_kmh: float | None
    approach_class: str | None
    distance_m: float | None
    n_fixes: int
    departure: bool = False  # class from a first fix after a silence (no regression)


def regression_fixes(
    fixes: Sequence[PositionFix], now: datetime, window_minutes: float
) -> list[PositionFix]:
    """Fixes the speed regression uses (``fixes`` sorted by time, none in the future).

    All fixes within ``window_minutes``. When they are fewer than ``MIN_FIXES`` or span
    less than ``MIN_SPAN_MINUTES`` (sparse reporting while travelling, or a burst of
    fixes within a minute), all fixes within ``EXTENDED_WINDOW_FACTOR`` x window are
    used instead, provided the newest one is within the window.
    """
    recent = [f for f in fixes if minutes_between(f.ts, now) <= window_minutes]
    if not recent or _usable(recent):
        return recent
    extended = [
        f for f in fixes if minutes_between(f.ts, now) <= EXTENDED_WINDOW_FACTOR * window_minutes
    ]
    return extended if _usable(extended) else recent


def _usable(fixes: Sequence[PositionFix]) -> bool:
    return (
        len(fixes) >= MIN_FIXES and minutes_between(fixes[0].ts, fixes[-1].ts) >= MIN_SPAN_MINUTES
    )


def compute_evidence(
    fixes: Sequence[PositionFix],
    now: datetime,
    window_minutes: float,
    max_accuracy_m: float,
) -> Evidence:
    """OLS slope of distance vs time over the window -> approach speed and class."""
    valid = [
        f
        for f in fixes
        if (f.accuracy_m is None or f.accuracy_m <= max_accuracy_m)
        and minutes_between(f.ts, now) >= -1e-9
    ]
    if not valid:
        return Evidence(None, None, None, 0)
    valid.sort(key=lambda f: f.ts)
    last = valid[-1]
    distance = (
        last.distance_m
        if minutes_between(last.ts, now) <= DISTANCE_MAX_AGE_FACTOR * window_minutes
        else None
    )
    recent = regression_fixes(valid, now, window_minutes)
    if len(recent) < MIN_FIXES or (minutes_between(recent[0].ts, recent[-1].ts) < MIN_SPAN_MINUTES):
        return _departure(valid, now, window_minutes, distance, len(recent))
    speed = _weighted_speed(recent)
    return Evidence(speed, classify_speed(speed), distance, len(recent))


def evidence_key(approach_class: str | None, distance_m: float | None) -> str | None:
    """Calibration key of the GPS evidence (see EVIDENCE_KEYS); None without any."""
    base = approach_class or (SILENT if distance_m is not None else None)
    if base is None:
        return None
    return base + NEAR_SUFFIX if distance_m is not None and distance_m <= NEAR_DISTANCE_M else base


def is_approach(key: str | None) -> bool:
    """True for the approach classes, near or not."""
    return key is not None and key.removesuffix(NEAR_SUFFIX) in APPROACH_CLASSES


def _weight(f: PositionFix) -> float:
    acc = DEFAULT_ACCURACY_M if f.accuracy_m is None else f.accuracy_m
    return 1.0 / max(acc, MIN_WEIGHT_ACCURACY_M) ** 2


def _weighted_speed(fixes: Sequence[PositionFix]) -> float:
    """Approach speed (km/h, > 0 toward home): least squares weighted by 1 / accuracy^2."""
    xs = [minutes_between(fixes[0].ts, f.ts) for f in fixes]
    ys = [f.distance_m for f in fixes]
    ws = [_weight(f) for f in fixes]
    sw = sum(ws)
    mx = sum(w * x for w, x in zip(ws, xs, strict=True)) / sw
    my = sum(w * y for w, y in zip(ws, ys, strict=True)) / sw
    sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs, strict=True))
    if sxx <= 0:
        return 0.0
    sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys, strict=True))
    return -(sxy / sxx) * 60.0 / 1000.0


def _departure(
    valid: Sequence[PositionFix],
    now: datetime,
    window_minutes: float,
    distance: float | None,
    n_recent: int,
) -> Evidence:
    """Departure evidence from the first fix(es) after a silence (see the constants)."""
    none = Evidence(None, None, distance, n_recent)
    horizon = EXTENDED_WINDOW_FACTOR * window_minutes
    new = [f for f in valid if minutes_between(f.ts, now) <= horizon]
    older = [f for f in valid if minutes_between(f.ts, now) > horizon]
    if not new or not older or minutes_between(new[-1].ts, now) > window_minutes:
        return none
    anchor = older[-1]
    if minutes_between(anchor.ts, new[0].ts) < DEPARTURE_SILENCE_MINUTES:
        return none
    latest = new[-1]
    noise = (anchor.accuracy_m or DEFAULT_ACCURACY_M) + (latest.accuracy_m or DEFAULT_ACCURACY_M)
    if anchor.distance_m - latest.distance_m <= max(DEPARTURE_MIN_DISPLACEMENT_M, noise):
        return none
    speed = None
    if len(new) >= 2 and minutes_between(new[0].ts, latest.ts) >= MIN_SPAN_MINUTES:
        speed = _weighted_speed(new)
    if speed is None or speed < CLASS_UPPER_KMH[2]:  # unknown or not clearly approaching
        return Evidence(None, "approach", distance, n_recent, departure=True)
    return Evidence(speed, classify_speed(speed), distance, n_recent, departure=True)


def _solve_scale(lrs: Sequence[float]) -> float:
    """Find k so per-class shares s_c = k*LR/(1+k*LR) reproduce LR after normalisation."""

    def gap(k: float) -> float:
        s = [k * lr / (1 + k * lr) for lr in lrs]
        return k * sum(1 - x for x in s) / sum(s) - 1.0

    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if gap(mid) < 0:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def _default_counts() -> dict[str, tuple[float, float]]:
    """Prior pseudo-counts (returned, not returned) per class.

    Each side totals CALIBRATION_PRIOR_STRENGTH x classes. With q the class shares on the
    not-returned side, the returned shares are LR x q; both sum to 1 (so the mean LR under
    q is 1) and the ratio reproduces DEFAULT_LR exactly. q maximises the smallest
    per-class count on either side: every class gets a floor ``m * min(1, LR)^-1`` of
    share (m found by bisection), and the rest goes to the lowest- and highest-LR classes
    so that sum(q) = 1 and sum(LR x q) = 1. One observation then moves a class a little.
    """
    lrs = [DEFAULT_LR[c] for c in EVIDENCE_KEYS]
    inv = [1.0 / min(1.0, x) for x in lrs]
    lr_inv = sum(x * y for x, y in zip(lrs, inv, strict=True))
    lo_i, hi_i = lrs.index(min(lrs)), lrs.index(max(lrs))

    def spare(m: float) -> tuple[float, float]:
        return 1.0 - m * sum(inv), 1.0 - m * lr_inv  # mass and LR-mass left to place

    def feasible(m: float) -> bool:
        mass, lr_mass = spare(m)
        if mass < 0:
            return False
        if mass == 0:
            return abs(lr_mass) < 1e-12
        return lrs[lo_i] <= lr_mass / mass <= lrs[hi_i]

    lo, hi = 0.0, 1.0 / sum(inv)
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
    mass, lr_mass = spare(lo)
    q = [lo * x for x in inv]
    if hi_i != lo_i:
        e_hi = (lr_mass - lrs[lo_i] * mass) / (lrs[hi_i] - lrs[lo_i])
        q[hi_i] += max(e_hi, 0.0)
        q[lo_i] += max(mass - e_hi, 0.0)
    total = CALIBRATION_PRIOR_STRENGTH * len(lrs)
    return {
        name: (total * lr * share, total * share)
        for name, lr, share in zip(EVIDENCE_KEYS, lrs, q, strict=True)
    }


def _legacy_default_counts() -> dict[str, tuple[float, float]]:
    """Prior pseudo-counts of 0.4.0 (state without a ``prior`` marker)."""
    lrs = [DEFAULT_LR[c] for c in EVIDENCE_KEYS]
    k = _solve_scale(lrs)
    out = {}
    for name, lr in zip(EVIDENCE_KEYS, lrs, strict=True):
        share = k * lr / (1 + k * lr)
        out[name] = (CALIBRATION_PRIOR_STRENGTH * share, CALIBRATION_PRIOR_STRENGTH * (1 - share))
    return out


class LRCalibrator:
    """Per-class pseudo-counts for P(class | return) and P(class | no return)."""

    def __init__(self) -> None:
        self.returned: dict[str, float] = {}
        self.not_returned: dict[str, float] = {}
        self.reset()

    def reset(self) -> None:
        """Restore pseudo-counts that encode DEFAULT_LR exactly."""
        for name, (ret, notret) in _default_counts().items():
            self.returned[name] = ret
            self.not_returned[name] = notret

    def likelihood_ratio(self, approach_class: str | None) -> float:
        """LR = P(c | R) / P(c | not R), clamped; 1.0 when no class."""
        if approach_class is None or approach_class not in self.returned:
            return 1.0
        p_r = self.returned[approach_class] / sum(self.returned.values())
        p_n = self.not_returned[approach_class] / sum(self.not_returned.values())
        return min(max(p_r / p_n, LR_MIN), LR_MAX)

    def update(self, approach_class: str, returned: bool) -> None:
        """Add one observation of ``approach_class`` with its outcome."""
        if approach_class not in self.returned:
            return
        fresh = _DEFAULT_COUNTS
        for counts, default in (
            (self.returned, fresh.returned),
            (self.not_returned, fresh.not_returned),
        ):
            for c in counts:
                counts[c] = default[c] + (counts[c] - default[c]) * LR_COUNT_DECAY
        target = self.returned if returned else self.not_returned
        target[approach_class] += 1.0

    def has_observations(self) -> bool:
        """True once any count differs from the default pseudo-counts."""
        fresh = LRCalibrator()
        return any(
            abs(self.returned[c] - fresh.returned[c]) > 1e-9
            or abs(self.not_returned[c] - fresh.not_returned[c]) > 1e-9
            for c in fresh.returned
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prior": CALIBRATION_PRIOR_VERSION,
            "returned": dict(self.returned),
            "not_returned": dict(self.not_returned),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LRCalibrator:
        cal = cls()
        if any(key not in data.get("returned", {}) for key in EVIDENCE_KEYS):
            # Counts of another key set (before the distance bands): their normalisation
            # does not match; start from the defaults (load_history re-warms from fixes).
            return cal
        legacy = data.get("prior") != CALIBRATION_PRIOR_VERSION
        old = _legacy_default_counts() if legacy else {}
        for name in EVIDENCE_KEYS:
            ret = float(data.get("returned", {}).get(name, cal.returned[name]))
            notret = float(data.get("not_returned", {}).get(name, cal.not_returned[name]))
            if legacy:  # keep what was learned on top of the old prior, not the old prior
                ret = cal.returned[name] + max(ret - old[name][0], 0.0)
                notret = cal.not_returned[name] + max(notret - old[name][1], 0.0)
            cal.returned[name], cal.not_returned[name] = ret, notret
        return cal


_DEFAULT_COUNTS = LRCalibrator()

APPROACH_CLASSES: frozenset[str] = frozenset({"approach_slow", "approach", "approach_fast"})
SEGMENT_RESET_MINUTES = 10.0


class CalibrationSegments:
    """Decides when an approach class yields a GPS calibration observation.

    Approach classes count once per *approach segment*: a segment ends when the
    person has been in a non-approach class (still / away) for >= 10 minutes, or a
    full horizon after the class was counted. A drive-by followed by the real
    return in the same absence therefore yields one negative and one positive
    observation. Non-approach classes (still / away / away_fast) keep counting
    once per absence, so long stays do not flood the counts with negatives.
    """

    def __init__(self) -> None:
        self.absence_key: str | None = None
        self.seen: dict[str, datetime] = {}
        self.calm_since: datetime | None = None

    def observe(
        self, ts: datetime, approach_class: str | None, absence_key: str | None, horizon: float
    ) -> bool:
        """Register one observation; True if it should feed the calibrator."""
        if absence_key != self.absence_key:
            self.absence_key, self.seen, self.calm_since = absence_key, {}, None
        if approach_class is None:
            return False
        if (
            self.calm_since is not None
            and minutes_between(self.calm_since, ts) >= SEGMENT_RESET_MINUTES
        ):
            self.seen = {c: t for c, t in self.seen.items() if not is_approach(c)}
        if is_approach(approach_class):
            self.calm_since = None
        elif self.calm_since is None:
            self.calm_since = ts
        self.seen = {
            c: t
            for c, t in self.seen.items()
            if not is_approach(c) or minutes_between(t, ts) < horizon
        }
        if approach_class in self.seen:
            return False
        self.seen[approach_class] = ts
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.absence_key,
            "seen": {c: t.isoformat() for c, t in self.seen.items()},
            "calm": self.calm_since.isoformat() if self.calm_since else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationSegments:
        seg = cls()
        seg.absence_key = data.get("key")
        seg.seen = {c: datetime.fromisoformat(t) for c, t in (data.get("seen") or {}).items()}
        calm = data.get("calm")
        seg.calm_since = datetime.fromisoformat(calm) if calm else None
        return seg


# ------------------------------------------------------- pending GPS observations
@dataclass(frozen=True, slots=True)
class PendingObservation:
    """A GPS calibration observation waiting for its outcome.

    ``cls`` was seen at ``ts``; the outcome is "returned by ``horizon_end``".
    """

    ts: datetime
    cls: str
    horizon_end: datetime


def resolve_pending(
    pending: Sequence[PendingObservation],
    *,
    arrival: datetime | None = None,
    now: datetime | None = None,
) -> tuple[list[tuple[str, bool]], list[PendingObservation]]:
    """Split pending observations into ((class, returned) outcomes, still pending).

    With ``arrival``: observations whose window contains it returned, elapsed windows
    did not, and observations made after the arrival are stale (dropped). With ``now``
    only (still away): elapsed windows did not return.
    """
    done: list[tuple[str, bool]] = []
    keep: list[PendingObservation] = []
    for obs in pending:
        if arrival is not None:
            if obs.ts <= arrival <= obs.horizon_end:
                done.append((obs.cls, True))
            elif obs.horizon_end < arrival:
                done.append((obs.cls, False))
        elif now is not None and obs.horizon_end < now:
            done.append((obs.cls, False))
        else:
            keep.append(obs)
    return done, keep


def encode_pending(pending: Sequence[PendingObservation]) -> list[list[Any]]:
    """``[[ts, class, horizon_end], ...]`` with ISO timestamps (JSON-safe, exact)."""
    return [[o.ts.isoformat(), o.cls, o.horizon_end.isoformat()] for o in pending]


def decode_pending(data: Any) -> list[PendingObservation]:
    """Inverse of :func:`encode_pending`; unreadable rows are skipped."""
    out: list[PendingObservation] = []
    if not isinstance(data, list):
        return out
    for row in data:
        try:
            ts, cls, end = row
            start, stop = datetime.fromisoformat(ts), datetime.fromisoformat(end)
        except (TypeError, ValueError):
            continue
        if isinstance(cls, str) and start.tzinfo is not None and stop.tzinfo is not None:
            out.append(PendingObservation(start, cls, stop))
    return out


# ------------------------------------------------------- fusion helpers (from fusion.py)
P_MIN = 0.01
P_MAX = 0.99
# Habit floor/ceiling before fusion: a sharp habit (e.g. 0.005 at an odd time) must
# still let strong, calibrated GPS evidence through (LR up to 50 -> P ~ 0.5).
PRIOR_CLAMP = 0.02
MIN_POSITION_SPEED_KMH = 5.0
POSITION_ETA_MAX_HORIZONS = 3.0
# Radial (straight-line) door-to-door speed bound: roads are not straight, so even a
# motorway trip rarely closes the distance faster than this. Straight-line distance /
# this speed is a hard lower bound on the time needed to get home.
MAX_TRAVEL_SPEED_KMH = 90.0


def clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def fuse_probability(prior: float, likelihood_ratio: float) -> float:
    """logit(P) = logit(clamp(prior, 0.02, 0.98)) + ln(LR), final P clamped to [0.01, 0.99]."""
    z = logit(clamp(prior, PRIOR_CLAMP, 1 - PRIOR_CLAMP)) + math.log(max(likelihood_ratio, 1e-9))
    return clamp(sigmoid(z), P_MIN, P_MAX)


def min_travel_minutes(distance_m: float | None) -> float | None:
    """Lower bound on the time to get home: straight-line distance at MAX_TRAVEL_SPEED_KMH."""
    if distance_m is None:
        return None
    return max(distance_m, 0.0) / 1000.0 / MAX_TRAVEL_SPEED_KMH * 60.0


def position_eta_minutes(
    distance_m: float | None, speed_kmh: float | None, horizon_minutes: float
) -> float | None:
    """distance / speed when approaching faster than 5 km/h and within 3 horizons."""
    if distance_m is None or speed_kmh is None or speed_kmh <= MIN_POSITION_SPEED_KMH:
        return None
    minutes = (distance_m / 1000.0) / speed_kmh * 60.0
    if minutes > POSITION_ETA_MAX_HORIZONS * horizon_minutes:
        return None
    return minutes

"""Shared helpers for the pure model tests (imported after conftest sets sys.path)."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from hrp_core import ModelConfig, ModelInput, PositionFix
from hrp_core.synthetic import DEFAULT_TZ

TZ = DEFAULT_TZ
CONFIG = ModelConfig(timezone=TZ)


def local(day: date, minutes: float) -> datetime:
    """Local datetime ``minutes`` after midnight of ``day``."""
    return datetime(day.year, day.month, day.day, tzinfo=TZ) + timedelta(minutes=minutes)


def next_weekday(day: date, weekday: int) -> date:
    while day.weekday() != weekday:
        day += timedelta(days=1)
    return day


def approach_fixes(
    now: datetime,
    distance_now_m: float,
    speed_kmh: float,
    minutes: float = 10.0,
    every: float = 1.5,
) -> list[PositionFix]:
    """Clean fixes of a straight approach (negative speed = moving away)."""
    fixes = []
    for i in range(int(minutes / every), -1, -1):
        t = i * every
        dist = distance_now_m + speed_kmh * 1000.0 / 60.0 * t
        fixes.append(PositionFix(now - timedelta(minutes=t), max(dist, 0.0), 15.0))
    return fixes


def away_input(
    day: date, left_minutes: float, now_minutes: float, fixes: list[PositionFix] | None = None
) -> ModelInput:
    return ModelInput(
        now=local(day, now_minutes),
        is_home=False,
        left_at=local(day, left_minutes),
        fixes=fixes or (),
    )


def drive_person(
    model,  # hrp_core.model.PersonModel
    timeline,  # hrp_core.synthetic.Timeline
    *,
    step_min: float = 10.0,
    threshold: float = 0.6,
    fix_lookback_min: float = 30.0,
    on_close=None,  # callback(model, episode) after each closed absence
):
    """Drive a ``PersonModel`` like the coordinator over the *reported* transitions.

    While away, every ``step_min`` from the departure: predict with the recent fixes,
    feed the GPS calibration, record the landmark and resolve; at home, the arrival
    is confirmed after ``MIN_HOME_STAY_MINUTES`` (as the periodic update does).
    Returns the list of (episode, maturity report) after each close.
    """
    from hrp_core.base import PresenceTransition
    from hrp_core.episodes import MIN_HOME_STAY_MINUTES

    out = []
    trans = sorted(timeline.transitions, key=lambda t: t.ts)
    step = timedelta(minutes=step_min)
    lookback = timedelta(minutes=fix_lookback_min)
    stay = timedelta(minutes=MIN_HOME_STAY_MINUTES)

    def closed(ep) -> None:
        if ep is not None:
            out.append((ep, model.maturity(threshold)))
            if on_close is not None:
                on_close(model, ep)

    for i, tr in enumerate(trans):
        closed(model.observe_transition(PresenceTransition(tr.ts, tr.is_home)))
        nxt = trans[i + 1].ts if i + 1 < len(trans) else None
        if tr.is_home:
            if nxt is None or nxt - tr.ts >= stay:
                closed(model.resolve(tr.ts + stay, True))
            continue
        left = model.away_since or tr.ts
        t = left + step * max(1, int((tr.ts - left) / step) + 1)
        while nxt is not None and t < nxt:
            inp = ModelInput(
                now=t,
                is_home=False,
                left_at=left,
                fixes=timeline.recent_fixes(t, lookback, left),
            )
            pred = model.predict(inp)
            model.observe_gps(inp, pred)
            model.observe_landmark(t, pred.probability)
            model.resolve(t, False)
            t += step
    return out

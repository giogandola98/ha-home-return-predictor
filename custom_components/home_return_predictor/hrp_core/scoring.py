"""Per-episode scoring (spec section 4.7), rebuilt by replaying the permanent episode store.

One ``ScoreRecord`` per routine episode: Brier sums of the habit model and of the
duration-only baseline over the episode's landmarks, plus the probabilities that were
actually served (if any). Records are a pure function of the store, so holidays and
restarts never erase skill.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo

from .base import AbsenceEpisode
from .episodes import EpisodeStore, minutes_between
from .evaluation import DurationOnly, Predictor, _checked
from .types import Episode

DEFAULT_STEP_MIN = 10
MAX_LANDMARKS = 216
SERVED_SCALE = 200  # served byte = round(p * 200), 0..200


def landmarks(
    left_at: datetime,
    returned_at: datetime,
    step_min: int = DEFAULT_STEP_MIN,
    max_n: int = MAX_LANDMARKS,
) -> list[datetime]:
    """Times ``left_at + k * step`` (k >= 1) strictly before ``returned_at``.

    At most ``max_n`` are kept. When there would be more, the *last* ``max_n`` (nearest
    the return) are kept: the spec's intent is to keep the arrival end, where the
    alarms matter.
    """
    step = timedelta(minutes=step_min)
    out: list[datetime] = []
    t = left_at + step
    while t < returned_at:
        out.append(t)
        t += step
    return out[-max_n:] if max_n > 0 else []


def encode_served(probs: Sequence[float]) -> bytes:
    """One byte per landmark: ``round(p * 200)``, clamped to 0..200."""
    return bytes(min(max(round(p * SERVED_SCALE), 0), SERVED_SCALE) for p in probs)


def decode_served(data: bytes) -> list[float]:
    return [b / SERVED_SCALE for b in data]


@dataclass(frozen=True, slots=True)
class ScoreRecord:
    """Score of one closed routine episode.

    ``index`` is the departure as epoch seconds (stable across rebuilds). ``n`` is the
    number of landmarks; the Brier fields are *sums* of squared errors over them.
    ``served`` is None when nothing was served (migrated / recorder episodes).
    """

    index: int
    n: int
    habit_brier: float
    base_brier: float
    served: bytes | None = None


@dataclass(frozen=True, slots=True)
class AlarmResult:
    hit: bool
    false_alarms: int
    lead_min: float | None
    alarm_entries: int = 0  # landmarks with the signal on
    true_alarm_entries: int = 0  # ... of which the return was within the horizon


def alarm_runs(
    probs: Sequence[float],
    outcomes: Sequence[int],
    threshold: float,
    off_hysteresis: float = 0.05,
    *,
    minutes_to_return: Sequence[float] | None = None,
    step_min: float = DEFAULT_STEP_MIN,
) -> AlarmResult:
    """The single alarm rule (also used by ``evaluation``).

    A run starts at the first landmark with ``p >= threshold`` and stays on while
    ``p >= threshold - off_hysteresis``. A run containing a landmark whose outcome is 1
    is a *hit* (the first such run sets ``lead_min``: minutes from its first "on"
    landmark to the arrival); a run without one is a *false alarm*.

    ``minutes_to_return`` gives the minutes from each landmark to the arrival; when
    omitted the landmarks are taken to be ``step_min`` apart, the last one a step
    before the arrival.
    """
    if len(probs) != len(outcomes):
        raise ValueError("probs and outcomes differ in length")
    n = len(probs)
    if minutes_to_return is None:
        minutes_to_return = [(n - i) * float(step_min) for i in range(n)]
    elif len(minutes_to_return) != n:
        raise ValueError("minutes_to_return and probs differ in length")
    off = threshold - off_hysteresis
    hit, false_alarms, lead = False, 0, None
    entries = true_entries = 0
    start: int | None = None
    positive = False

    def close() -> None:
        nonlocal hit, false_alarms, lead
        if not positive:
            false_alarms += 1
        elif not hit:
            hit, lead = True, minutes_to_return[start]  # type: ignore[index]

    for i, (p, y) in enumerate(zip(probs, outcomes, strict=True)):
        on = p >= threshold if start is None else p >= off
        if on:
            if start is None:
                start, positive = i, False
            positive = positive or bool(y)
            entries += 1
            true_entries += bool(y)
        elif start is not None:
            close()
            start = None
    if start is not None:
        close()
    return AlarmResult(hit, false_alarms, lead, entries, true_entries)


def to_absence(episode: Episode, tz: tzinfo | None = None) -> AbsenceEpisode:
    """Adapter to the evaluation ``Predictor`` input (the old type goes away in Phase 3).

    The weekday is taken in ``tz`` (UTC when None); the holiday flag is not stored.
    """
    left = episode.left_at.astimezone(tz) if tz is not None else episode.left_at
    return AbsenceEpisode(episode.left_at, episode.returned_at, left.weekday(), False)


def score_episode(
    history: Sequence[Episode],
    episode: Episode,
    habit: Predictor,
    served: bytes | None,
    horizon_min: float,
    *,
    step_min: int = DEFAULT_STEP_MIN,
    tz: tzinfo | None = None,
) -> ScoreRecord:
    """Score ``episode`` given ``history`` (routine episodes that ended before its departure)."""
    return _score(
        tuple(to_absence(e, tz) for e in history), episode, habit, served, horizon_min, step_min
    )


def _score(
    history: tuple[AbsenceEpisode, ...],
    episode: Episode,
    habit: Predictor,
    served: bytes | None,
    horizon_min: float,
    step_min: int,
) -> ScoreRecord:
    times = landmarks(episode.left_at, episode.returned_at, step_min)
    if served is not None and len(served) != len(times):
        raise ValueError(f"served has {len(served)} bytes for {len(times)} landmarks")
    base = DurationOnly(horizon_min=horizon_min)
    habit_sum = base_sum = 0.0
    for t in times:
        y = 1.0 if minutes_between(t, episode.returned_at) <= horizon_min else 0.0
        habit_sum += (_checked("habit", habit(history, episode.left_at, t), t) - y) ** 2
        base_sum += (base(history, episode.left_at, t) - y) ** 2
    return ScoreRecord(int(episode.left_at.timestamp()), len(times), habit_sum, base_sum, served)


def replay_scores(
    store: EpisodeStore,
    habit: Predictor,
    horizon_min: float,
    *,
    served: Mapping[int, bytes] | None = None,
    step_min: int = DEFAULT_STEP_MIN,
    tz: tzinfo | None = None,
) -> list[ScoreRecord]:
    """Score every routine (kind ``e``) episode of ``store``, oldest first.

    Trips and excluded episodes yield no record. Deterministic: the history of an
    episode is the routine episodes that returned at or before its departure.
    ``served`` optionally maps ``ScoreRecord.index`` to the bytes served live.
    """
    routine = sorted(store.routine(), key=lambda e: e.left_at)
    adapted = {id(e): to_absence(e, tz) for e in routine}
    by_return = sorted(routine, key=lambda e: e.returned_at)
    returns = [e.returned_at for e in by_return]
    out: list[ScoreRecord] = []
    for ep in routine:
        ended = by_return[: bisect.bisect_right(returns, ep.left_at)]
        history = tuple(adapted[id(e)] for e in sorted(ended, key=lambda e: e.left_at))
        out.append(
            _score(
                history,
                ep,
                habit,
                (served or {}).get(int(ep.left_at.timestamp())),
                horizon_min,
                step_min,
            )
        )
    return out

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

from .alarms import DEFAULT_STEP_MIN, AlarmResult, alarm_runs
from .base import AbsenceEpisode
from .episodes import EpisodeStore, minutes_between
from .evaluation import DurationOnly, Predictor, checked_probability
from .types import Episode

__all__ = [
    "AlarmResult",
    "ScoreRecord",
    "alarm_runs",
    "decode_served",
    "encode_served",
    "landmarks",
    "replay_scores",
    "score_episode",
    "to_absence",
]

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
    ``habit`` holds the habit-only probabilities of the same landmarks (same byte
    encoding): the alarm rule falls back to them when nothing was served.
    """

    index: int
    n: int
    habit_brier: float
    base_brier: float
    served: bytes | None = None
    habit: bytes | None = None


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
    tz: tzinfo,
) -> ScoreRecord:
    """Score ``episode`` given ``history`` (routine episodes that ended before its departure).

    ``tz`` is the person's timezone (weekday of the history episodes). ValueError when a
    history episode returned after ``episode`` left: the score would see the future.
    """
    late = [e for e in history if e.returned_at > episode.left_at]
    if late:
        raise ValueError(
            f"history episode returned at {late[0].returned_at.isoformat()}, "
            f"after the departure {episode.left_at.isoformat()}"
        )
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
    habit_probs: list[float] = []
    for t in times:
        y = 1.0 if minutes_between(t, episode.returned_at) <= horizon_min else 0.0
        p = checked_probability("habit", habit(history, episode.left_at, t), t)
        habit_probs.append(p)
        habit_sum += (p - y) ** 2
        base_sum += (base(history, episode.left_at, t) - y) ** 2
    return ScoreRecord(
        int(episode.left_at.timestamp()),
        len(times),
        habit_sum,
        base_sum,
        served,
        encode_served(habit_probs),
    )


def replay_scores(
    store: EpisodeStore,
    habit: Predictor,
    horizon_min: float,
    *,
    served: Mapping[int, bytes] | None = None,
    step_min: int = DEFAULT_STEP_MIN,
    tz: tzinfo,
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

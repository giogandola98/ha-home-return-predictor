"""Per-episode scoring (spec section 4.7), rebuilt by replaying the permanent episode store.

One ``ScoreRecord`` per routine episode: Brier sums of the habit model and of the
duration-only baseline over the episode's landmarks, plus the probabilities that were
actually served (if any). Records are a pure function of the store, so holidays and
restarts never erase skill.

Only routine absences (kind ``e``) are scored. Trips (``t``) are not scored but are
part of every history, as for a live close (they stay in the risk sets, spec §4.4);
excluded absences (``x``) are neither. The replayed habit model gets no holiday flag
(``to_absence``). The served bytes, where recorded, are what the live model
(holiday-aware, with GPS) actually showed.
"""

from __future__ import annotations

import bisect
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, tzinfo

from .alarms import DEFAULT_STEP_MIN, AlarmResult, alarm_runs
from .base import AbsenceEpisode
from .baseline import DurationOnly, Predictor, checked_probability, is_trip
from .episodes import EpisodeStore, minutes_between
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
    ``q25_n`` counts the landmarks where a q25 of the arrival was published while the
    absence ran, ``q25_hits`` those where the arrival came earlier than it.
    ``pit`` holds the habit distribution's CDF at the arrival at each landmark (the
    PIT, same byte encoding; ``calibration``), None when the habit predictor cannot
    give it (evaluation baselines) or the record comes from an older store.
    """

    index: int
    n: int
    habit_brier: float
    base_brier: float
    served: bytes | None = None
    habit: bytes | None = None
    q25_hits: int = 0
    q25_n: int = 0
    pit: bytes | None = None


def to_absence(episode: Episode, tz: tzinfo | None = None) -> AbsenceEpisode:
    """Adapter to the evaluation ``Predictor`` input.

    The weekday is taken in ``tz`` (UTC when None). A rest day on a weekday is a
    holiday (``habit.to_episodes`` turns it back into the same day type).
    """
    left = episode.left_at.astimezone(tz) if tz is not None else episode.left_at
    weekday = left.weekday()
    holiday = episode.day_type == "r" and weekday < 5
    return AbsenceEpisode(episode.left_at, episode.returned_at, weekday, holiday)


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
    """Score ``episode`` given ``history`` (routine episodes and trips that ended before
    its departure).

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
    pools: tuple[Sequence[float], Sequence[float]] | None = None,
) -> ScoreRecord:
    times = landmarks(episode.left_at, episode.returned_at, step_min)
    if served is not None and len(served) != len(times):
        raise ValueError(f"served has {len(served)} bytes for {len(times)} landmarks")
    duration_only = DurationOnly(horizon_min=horizon_min)
    if pools is None:
        base: Predictor = duration_only
    else:  # the same prediction from duration pools kept sorted by the caller

        def base(_history: Sequence[AbsenceEpisode], left_at: datetime, now: datetime) -> float:
            return duration_only.from_pools(pools[0], pools[1], left_at, now)

    # the horizon probability and the PIT of the arrival from one habit mixture
    both = getattr(habit, "probabilities", None)
    habit_sum = base_sum = 0.0
    habit_probs: list[float] = []
    pits: list[float] = []
    for t in times:
        remaining = minutes_between(t, episode.returned_at)
        y = 1.0 if remaining <= horizon_min else 0.0
        if both is not None:
            raw, u = both(history, episode.left_at, t, (horizon_min, remaining))
            pits.append(u)
        else:
            raw = habit(history, episode.left_at, t)
        p = checked_probability("habit", raw, t)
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
        pit=encode_served(pits) if both is not None else None,
    )


def replay_scores(
    store: EpisodeStore,
    habit: Predictor,
    horizon_min: float,
    *,
    served: Mapping[int, bytes] | None = None,
    step_min: int = DEFAULT_STEP_MIN,
    tz: tzinfo,
    only: Collection[int] | None = None,
) -> list[ScoreRecord]:
    """Score every routine (kind ``e``) episode of ``store``, oldest first.

    Trips and excluded episodes yield no record. Deterministic: the history of an
    episode is the routine episodes and trips (not the excluded ones) that returned at
    or before its departure, as for a live close: trips stay in every risk set (spec
    §4.4).
    ``served`` optionally maps ``ScoreRecord.index`` to the bytes served live.
    ``only`` restricts the records to these indices (departure epoch seconds); the
    histories are the same as in a full replay, so each record is identical.

    The history grows incrementally (one insertion per episode, in return order), so
    building it costs O(n) per scored episode instead of a sort.
    """
    routine = sorted(store.routine(), key=lambda e: e.left_at)
    by_return = sorted((e for e in store.all() if e.kind != "x"), key=lambda e: e.returned_at)
    wanted = None if only is None else set(only)
    history: list[AbsenceEpisode] = []  # ended episodes, sorted by departure
    lefts: list[datetime] = []
    short: list[float] = []  # DurationOnly pools, kept sorted (no re-sort per episode)
    every: list[float] = []
    j = 0
    out: list[ScoreRecord] = []
    for ep in routine:
        while j < len(by_return) and by_return[j].returned_at <= ep.left_at:
            ended = by_return[j]
            k = bisect.bisect_right(lefts, ended.left_at)
            lefts.insert(k, ended.left_at)
            absence = to_absence(ended, tz)
            history.insert(k, absence)
            minutes = absence.duration_minutes
            if not is_trip(absence):
                bisect.insort(short, minutes)
            bisect.insort(every, minutes)
            j += 1
        index = int(ep.left_at.timestamp())
        if wanted is not None and index not in wanted:
            continue
        out.append(
            _score(
                tuple(history),
                ep,
                habit,
                (served or {}).get(index),
                horizon_min,
                step_min,
                (short, every),
            )
        )
    return out

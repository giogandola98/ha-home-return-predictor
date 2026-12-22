"""Episode building and filtering."""

from __future__ import annotations

from datetime import date, timedelta

from model_helpers import CONFIG, away_input, local

from hrp_core import KernelBayesReturnModel, PresenceTransition
from hrp_core.episodes import MIN_HOME_STAY_MINUTES, build_episodes

DAY = date(2026, 3, 2)  # Monday


def _absence(start_min: float, minutes: float) -> list[PresenceTransition]:
    start = local(DAY, start_min)
    return [
        PresenceTransition(start, False),
        PresenceTransition(start + timedelta(minutes=minutes), True),
    ]


def test_short_absences_dropped_and_trips_separated() -> None:
    transitions = [
        PresenceTransition(local(DAY, 0), True),
        *_absence(8 * 60, 5),  # GPS bounce: dropped
        *_absence(9 * 60, 9.9),  # still < 10 min: dropped
        *_absence(10 * 60, 10.5),  # kept
        *_absence(12 * 60, 300),  # kept
        *_absence(24 * 60, 40 * 60),  # 40 h: trip
    ]
    built = build_episodes(transitions, CONFIG)
    assert [round(e.duration_minutes, 1) for e in built.episodes] == [10.5, 300.0]
    assert len(built.trips) == 1 and built.trips[0].duration_minutes == 2400
    assert built.episodes[0].weekday == 0
    assert built.is_home is True and built.away_since is None


def test_duplicates_and_open_absence() -> None:
    transitions = [
        PresenceTransition(local(DAY, 60), False),
        PresenceTransition(local(DAY, 70), False),  # duplicate away: ignored
        PresenceTransition(local(DAY, 200), True),
        PresenceTransition(local(DAY, 300), False),
    ]
    built = build_episodes(transitions, CONFIG)
    assert len(built.episodes) == 1 and built.episodes[0].duration_minutes == 140
    assert built.is_home is False and built.away_since == local(DAY, 300)


def test_live_observation_matches_filters() -> None:
    model = KernelBayesReturnModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, 0), True))
    model.observe_transition(PresenceTransition(local(DAY, 60), False))
    assert model.observe_transition(PresenceTransition(local(DAY, 65), True)) is None
    model.observe_transition(PresenceTransition(local(DAY, 120), False))
    ep = model.observe_transition(PresenceTransition(local(DAY, 240), True), is_holiday=True)
    assert ep is not None and ep.duration_minutes == 120 and ep.is_holiday
    model.observe_transition(PresenceTransition(local(DAY, 300), False))
    model.observe_transition(PresenceTransition(local(DAY, 300 + 37 * 60), True))
    assert len(model.episodes()) == 1 and len(model.trips()) == 1


def test_holidays_marked() -> None:
    built = build_episodes(_absence(9 * 60, 60), CONFIG, holidays=[local(DAY, 0)])
    assert built.episodes[0].is_holiday


def test_short_home_stay_does_not_split_absence() -> None:
    """Driving past home / GPS jitter at the zone edge: one absence, not two."""
    start = local(DAY, 8 * 60)
    transitions = [
        PresenceTransition(local(DAY, 0), True),
        PresenceTransition(start, False),
        PresenceTransition(start + timedelta(minutes=240), True),  # 1 min blip
        PresenceTransition(start + timedelta(minutes=241), False),
        PresenceTransition(start + timedelta(minutes=540), True),
        PresenceTransition(start + timedelta(minutes=600), False),  # 60 min at home
        PresenceTransition(start + timedelta(minutes=660), True),
    ]
    built = build_episodes(transitions, CONFIG)
    assert [e.duration_minutes for e in built.episodes] == [540.0, 60.0]
    # Still away after a blip: the open absence keeps its real start.
    built = build_episodes(transitions[:4], CONFIG)
    assert built.episodes == [] and built.away_since == start


def test_live_short_home_stay_continues_absence() -> None:
    """Live: leaving again within MIN_HOME_STAY_MINUTES continues the same absence."""
    model = KernelBayesReturnModel(CONFIG)
    left = local(DAY, 8 * 60)
    model.observe_transition(PresenceTransition(local(DAY, 0), True))
    model.observe_transition(PresenceTransition(left, False))
    for minute in range(8 * 60 + 150, 8 * 60 + 240, 10):  # far from home: no return expected
        inp = away_input(DAY, 8 * 60, minute)
        model.log_prediction(inp, model.predict(inp))
    pending = len(model._log.pending)
    assert pending > 0
    blip = left + timedelta(minutes=240)
    model.observe_transition(PresenceTransition(blip, True))
    model.resolve(blip + timedelta(minutes=2), True)
    model.observe_transition(PresenceTransition(blip + timedelta(minutes=3), False))
    assert model.episodes() == [] and model.away_since == left
    assert model._log.resolved == [] and len(model._log.pending) == pending
    # The real return settles everything against the real arrival.
    back = left + timedelta(minutes=540)
    ep = model.observe_transition(PresenceTransition(back, True))
    assert ep is not None and ep.duration_minutes == 540
    model.resolve(back + timedelta(minutes=MIN_HOME_STAY_MINUTES), True)
    assert len(model._log.resolved) == pending
    assert all(e.outcome == 0 for e in model._log.resolved)  # horizons elapsed before return
    assert len(model.episodes()) == 1


# --------------------------------------------------------------------------
# Permanent episode store (v1 phase 2)
# --------------------------------------------------------------------------

from datetime import UTC, datetime  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import pytest  # noqa: E402

from hrp_core.episodes import MAX_EPISODES, EpisodeStore  # noqa: E402
from hrp_core.types import Episode  # noqa: E402

T0 = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)


def _ep(
    minutes: float,
    hours: float = 2.0,
    kind: str = "e",
    day_type: str = "w",
    source: str = "l",
) -> Episode:
    left = T0 + timedelta(minutes=minutes)
    return Episode(left, left + timedelta(hours=hours), kind, day_type, source)  # type: ignore[arg-type]


def test_episode_rejects_naive_and_backwards() -> None:
    with pytest.raises(ValueError):
        Episode(datetime(2026, 1, 1, 8), T0, "e", "w", "l")
    with pytest.raises(ValueError):
        Episode(T0, T0 - timedelta(seconds=1), "e", "w", "l")
    with pytest.raises(ValueError):
        Episode(T0, T0 + timedelta(hours=1), "q", "w", "l")  # type: ignore[arg-type]


def test_episode_normalises_to_utc_across_dst() -> None:
    rome = ZoneInfo("Europe/Rome")
    left = datetime(2026, 10, 25, 1, 30, tzinfo=rome, fold=0)  # ambiguous hour
    back = datetime(2026, 10, 25, 2, 30, tzinfo=rome, fold=1)
    ep = Episode(left, back, "e", "w", "l")
    assert ep.left_at.tzinfo is UTC
    assert (ep.returned_at - ep.left_at) == timedelta(hours=2)


def test_columns_round_trip_exact_to_the_second() -> None:
    store = EpisodeStore()
    for i in range(30):
        store.add(_ep(i * 600 + 7, hours=0.5 + i / 7, kind="tex"[i % 3], source="mrl"[i % 3]))
    cols = store.to_columns()
    assert len(cols["l"]) == len(cols["r"]) == len(cols["k"]) == len(cols["dt"]) == 30
    assert all(isinstance(v, int) for v in cols["l"] + cols["r"])
    again = EpisodeStore.from_columns(cols)
    assert again.all() == store.all()


def test_from_columns_validation() -> None:
    cols = EpisodeStore([_ep(0)]).to_columns()
    bad = dict(cols, r=[])
    with pytest.raises(ValueError):
        EpisodeStore.from_columns(bad)
    no_version = {k: v for k, v in cols.items() if k != "v"}
    with pytest.raises(ValueError):
        EpisodeStore.from_columns(no_version)


def test_merge_dedupes_within_tolerance_and_prefers_newer_source() -> None:
    store = EpisodeStore([_ep(0, source="m")])
    changed = store.merge([_ep(9, hours=3, source="r")])
    assert changed == 1 and len(store.all()) == 1
    assert store.all()[0].source == "r"
    # older source does not replace a newer one
    assert store.merge([_ep(5, source="m")]) == 0
    assert store.all()[0].source == "r"
    # live wins over recorder
    assert store.merge([_ep(1, source="l")]) == 1
    assert store.all()[0].source == "l"
    # beyond tolerance: a new episode
    assert store.merge([_ep(12, source="l")]) == 1
    assert len(store.all()) == 2


def test_merge_keeps_sorted_and_counts_added() -> None:
    store = EpisodeStore([_ep(1000), _ep(0)])
    assert [e.left_at for e in store.all()] == sorted(e.left_at for e in store.all())
    assert store.merge([_ep(500), _ep(2000), _ep(1003, source="m")]) == 2
    lefts = [e.left_at for e in store.all()]
    assert lefts == sorted(lefts) and len(lefts) == 4


def test_no_method_drops_by_age() -> None:
    old = Episode(
        datetime(2015, 1, 1, tzinfo=UTC),
        datetime(2015, 1, 1, 5, tzinfo=UTC),
        "e",
        "w",
        "m",
    )
    store = EpisodeStore([old, _ep(0)])
    store.merge([_ep(10_000)])
    store.exclude(T0, T0 + timedelta(days=1))
    store.include(T0, T0 + timedelta(days=1))
    EpisodeStore.from_columns(store.to_columns())
    assert old in store.all() and len(store.all()) == 3


def test_cap_drops_the_oldest() -> None:
    store = EpisodeStore()
    for i in range(MAX_EPISODES):
        store.add(_ep(i * 20, hours=0.2))
    assert len(store.all()) == MAX_EPISODES
    first = store.all()[0]
    store.add(_ep(MAX_EPISODES * 20, hours=0.2))
    assert len(store.all()) == MAX_EPISODES
    assert store.all()[0] != first and store.all()[0].left_at == first.left_at + timedelta(
        minutes=20
    )


def test_exclude_include_restores_kind_and_is_idempotent() -> None:
    store = EpisodeStore([_ep(0, kind="e"), _ep(60 * 24, kind="t"), _ep(60 * 48, kind="e")])
    start, end = T0 + timedelta(hours=-1), T0 + timedelta(days=1, hours=1)
    assert store.exclude(start, end) == 2
    store.exclude(start, end)  # again: still remembers the original kinds
    assert [e.kind for e in store.all()] == ["x", "x", "e"]
    assert len(store.routine()) == 1
    # round trip keeps the excluded state and the memory of the original kind
    store = EpisodeStore.from_columns(store.to_columns())
    assert store.include(start, end) == 2
    assert [e.kind for e in store.all()] == ["e", "t", "e"]


def test_exclude_end_is_exclusive() -> None:
    store = EpisodeStore([_ep(0)])
    store.exclude(T0 - timedelta(hours=1), T0)
    assert store.all()[0].kind == "e"


def test_routine_is_kind_e_only() -> None:
    store = EpisodeStore([_ep(0, kind="e"), _ep(100, kind="t"), _ep(200, kind="x")])
    assert [e.kind for e in store.routine()] == ["e"]
    assert len(store.all()) == 3

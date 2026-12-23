"""Episode building and filtering."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from model_helpers import CONFIG, approach_fixes, away_input, local

from hrp_core import PersonModel, PresenceTransition
from hrp_core.episodes import MAX_EPISODES, MIN_HOME_STAY_MINUTES, EpisodeStore, build_episodes
from hrp_core.types import Episode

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
    model = PersonModel(CONFIG)
    model.observe_transition(PresenceTransition(local(DAY, 0), True))
    model.observe_transition(PresenceTransition(local(DAY, 60), False))
    assert model.observe_transition(PresenceTransition(local(DAY, 65), True)) is None
    model.observe_transition(PresenceTransition(local(DAY, 120), False), is_holiday=True)
    model.observe_transition(PresenceTransition(local(DAY, 240), True))
    # closed once the stay at home is confirmed (here: by the next departure)
    ep = model.observe_transition(PresenceTransition(local(DAY, 300), False))
    assert ep is not None and ep.duration == timedelta(minutes=120) and ep.day_type == "r"
    model.observe_transition(PresenceTransition(local(DAY, 300 + 37 * 60), True))
    model.resolve(local(DAY, 300 + 37 * 60 + MIN_HOME_STAY_MINUTES), True)
    assert model.episode_counts() == {"e": 1, "t": 1, "x": 0}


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
    model = PersonModel(CONFIG)
    left = local(DAY, 8 * 60)
    model.observe_transition(PresenceTransition(local(DAY, 0), True))
    model.observe_transition(PresenceTransition(left, False))
    for minute in range(8 * 60 + 150, 8 * 60 + 240, 10):  # far from home: no return expected
        inp = away_input(DAY, 8 * 60, minute, approach_fixes(local(DAY, minute), 40_000, 0.0))
        model.observe_gps(inp, model.predict(inp))
    pending = list(model.gps.pending)  # GPS calibration observations
    assert pending
    blip = left + timedelta(minutes=240)
    model.observe_transition(PresenceTransition(blip, True))
    model.resolve(blip + timedelta(minutes=2), True)
    model.observe_transition(PresenceTransition(blip + timedelta(minutes=3), False))
    assert model.store.all() == [] and model.away_since == left
    assert model.gps.pending == pending  # nothing settled against the blip
    before = model.gps.calibrator.to_dict()
    # The real return settles everything against the real arrival.
    back = left + timedelta(minutes=540)
    model.observe_transition(PresenceTransition(back, True))
    ep = model.resolve(back + timedelta(minutes=MIN_HOME_STAY_MINUTES), True)
    assert ep is not None and ep.duration == timedelta(minutes=540)
    assert model.gps.pending == []
    assert model.gps.calibrator.to_dict() != before  # horizons elapsed: "not returned" counted
    assert model.episode_counts()["e"] == 1


# --------------------------------------------------------------------------
# Permanent episode store (v1 phase 2)
# --------------------------------------------------------------------------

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
    # beyond tolerance and not overlapping: a new episode (an overlapping one, even
    # 12 min off, would be the same absence since the Phase 2 review)
    assert store.merge([_ep(130, source="l")]) == 1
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


def test_merge_equal_source_overlap_replaces_and_identical_is_no_change() -> None:
    """Phase 2 review ruling: an overlapping row of equal precedence is replaced
    (was: the stored one kept on a tie)."""
    store = EpisodeStore([_ep(0, hours=1, source="r")])
    newer = _ep(3, hours=5, source="r")
    assert store.merge([newer]) == 1
    assert store.all() == [newer]
    assert store.merge([newer]) == 0  # the same recorder row again


def test_merge_overlap_beyond_tolerance_gives_no_duplicate() -> None:
    store = EpisodeStore([_ep(0, hours=8, source="m")])
    shifted = _ep(15, hours=8, source="r")  # departure 15 min off, same absence
    assert store.merge([shifted]) == 1
    assert store.all() == [shifted]
    # an older source overlapping a newer one is dropped
    assert store.merge([_ep(-20, hours=8, source="m")]) == 0
    assert store.all() == [shifted]


def test_merge_never_replaces_a_live_row() -> None:
    live = _ep(0, hours=8, source="l")
    store = EpisodeStore([live])
    assert store.merge([_ep(15, hours=8, source="r"), _ep(-30, hours=2, source="r")]) == 0
    assert store.merge([_ep(5, hours=1, source="m")]) == 0
    assert store.all() == [live]
    # a later live report of the same absence replaces it (equal precedence)
    corrected = _ep(0, hours=9, source="l")
    assert store.merge([corrected]) == 1 and store.all() == [corrected]


def test_merge_same_source_close_but_disjoint_are_two_absences() -> None:
    store = EpisodeStore([_ep(0, hours=0.1, source="l")])  # 6 minutes
    assert store.merge([_ep(9, hours=1, source="l")]) == 1
    assert len(store) == 2


def test_merge_overlap_spanning_several_rows_replaces_them_all() -> None:
    store = EpisodeStore([_ep(0, hours=2, source="m"), _ep(180, hours=2, source="m")])
    whole = _ep(30, hours=6, source="r")
    assert store.merge([whole]) == 1
    assert store.all() == [whole]


def test_subsecond_input_truncated_and_round_trips() -> None:
    left = T0 + timedelta(microseconds=900_000)
    ep = Episode(left, left + timedelta(hours=1, microseconds=999_999), "e", "w", "l")
    assert ep.left_at == T0 and ep.returned_at == T0 + timedelta(hours=1, seconds=1)
    store = EpisodeStore([ep])
    assert EpisodeStore.from_columns(store.to_columns()).all() == store.all()


def test_merge_perf_5000_into_5000() -> None:
    store = EpisodeStore([_ep(i * 30, hours=0.1, source="m") for i in range(5000)])
    incoming = [_ep(i * 30 + 1, hours=0.1, source="l") for i in range(5000)]
    t = time.perf_counter()
    assert store.merge(incoming) == 5000
    assert time.perf_counter() - t < 0.5
    assert len(store) == 5000


def test_from_columns_keeps_newest_when_over_cap() -> None:
    n = MAX_EPISODES + 10
    cols = {
        "v": 1,
        "l": [1_800_000_000 + i * 100 for i in range(n)],
        "r": [1_800_000_050 + i * 100 for i in range(n)],
        "k": "e" * n,
        "dt": "w" * n,
        "src": "l" * n,
    }
    store = EpisodeStore.from_columns(cols)
    assert len(store) == MAX_EPISODES
    assert int(store.all()[0].left_at.timestamp()) == 1_800_000_000 + 10 * 100


def test_merge_replacing_excluded_stays_excluded_with_new_orig() -> None:
    store = EpisodeStore([_ep(0, kind="e", source="m")])
    store.exclude(T0 - timedelta(hours=1), T0 + timedelta(hours=1))
    assert store.merge([_ep(2, kind="t", source="l")]) == 1
    assert [e.kind for e in store.all()] == ["x"] and store.all()[0].source == "l"
    store.include(T0 - timedelta(hours=1), T0 + timedelta(hours=1))
    assert store.all()[0].kind == "t"


def test_x_over_nonexcluded_records_orig_e() -> None:
    store = EpisodeStore([_ep(0, kind="t", source="m")])
    store.merge([_ep(1, kind="x", source="l")])
    store.include(T0 - timedelta(hours=1), T0 + timedelta(hours=1))
    assert store.all()[0].kind == "e"
    # same invariant through add()
    s2 = EpisodeStore([_ep(0, kind="x")])
    assert s2.to_columns()["ok"] == "e"


def test_merge_does_not_count_episode_dropped_by_cap() -> None:
    store = EpisodeStore([_ep(100_000 + i * 30, hours=0.1) for i in range(MAX_EPISODES)])
    assert store.merge([_ep(0, hours=0.1)]) == 0  # older than everything: dropped
    assert len(store) == MAX_EPISODES


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.__setitem__("r", [None]),
        lambda c: c.__setitem__("l", ["x"]),
        lambda c: c.__setitem__("k", "q"),
        lambda c: c.__setitem__("l", 5),
        lambda c: c.pop("src"),
        lambda c: c.__setitem__("l", [10**30]),
    ],
)
def test_from_columns_corrupt_raises_value_error(mutate) -> None:
    cols = EpisodeStore([_ep(0)]).to_columns()
    mutate(cols)
    with pytest.raises(ValueError):
        EpisodeStore.from_columns(cols)


@pytest.mark.parametrize("bad", ["q", "x", [7], [None], ["ee"], [["e"]]])
def test_from_columns_rejects_invalid_original_kind(bad) -> None:
    """Each ``ok`` element must be one of "e", "t", "-" (Task 5 review)."""
    cols = EpisodeStore([_ep(0, kind="x")]).to_columns()
    cols["ok"] = bad
    with pytest.raises(ValueError):
        EpisodeStore.from_columns(cols)


def test_merge_reimporting_an_excluded_row_is_no_change() -> None:
    """Phase 2 follow-up (a): the stored row is kind ``x`` with original kind ``e``;
    the same absence re-imported as ``e`` leaves the store as it is."""
    store = EpisodeStore([_ep(0, kind="e", source="r")])
    store.exclude(T0 - timedelta(hours=1), T0 + timedelta(hours=1))
    before = store.to_columns()
    assert store.merge([_ep(0, kind="e", source="r")]) == 0
    assert store.to_columns() == before
    # a re-import with another original kind is a real change
    assert store.merge([_ep(0, kind="t", source="r")]) == 1
    assert store.to_columns()["ok"] == "t"


def test_merge_finds_overlaps_when_stored_rows_overlap_each_other() -> None:
    """Phase 2 follow-up (b): no one-row lookback. A long stored row overlapped by a
    shorter later one must still be found by an incoming row inside it."""
    long_row = _ep(0, hours=10, source="m")
    short_row = _ep(60, hours=1, source="m")
    store = EpisodeStore([long_row, short_row])  # add() does not dedupe
    incoming = _ep(300, hours=1, source="r")  # 05:00-06:00, inside long_row only
    assert store.merge([incoming]) == 1
    assert store.all() == [short_row, incoming]


@pytest.mark.parametrize("source", ["m", "l"])
def test_merge_perf_with_one_365_day_row(source: str) -> None:
    """Fix round 1 (M1): one very long stored row must not make every merge scan
    its whole span (``m``: replaced by the first merge; ``l``: kept throughout)."""
    rows = [_ep(i * 480, hours=1, source="m") for i in range(4999)]
    rows.append(_ep(-10, hours=365 * 24, source=source))
    store = EpisodeStore(rows)
    incoming = [_ep(i * 480 + 1, hours=1, source="r") for i in range(5000)]
    t = time.perf_counter()
    store.merge(incoming)
    assert time.perf_counter() - t < 0.5


def test_merge_finds_a_multi_day_row_far_before_the_window() -> None:
    trip = _ep(0, hours=5 * 24, source="m")
    store = EpisodeStore([trip, _ep(60, hours=1, source="m"), _ep(24 * 60, hours=1, source="m")])
    incoming = _ep(4 * 24 * 60, hours=1, source="r")  # day 4, inside the trip only
    assert store.merge([incoming]) == 1
    assert trip not in store.all() and incoming in store.all() and len(store) == 3

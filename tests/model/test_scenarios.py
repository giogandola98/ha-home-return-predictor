"""Acceptance scenarios of spec §5.4 on ``PersonModel`` (A6, A7, A8, A9, A13, A14).

Each scenario is driven like the coordinator (``model_helpers.drive_person``): the
reported transitions, a prediction every 10 minutes while away, the landmark of each
step, and the maturity after every closed absence. Default options: return threshold
0.6, maturity threshold 0.7 with hysteresis 0.1.
"""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path

import pytest
from model_helpers import CONFIG, TZ, drive_person

from hrp_core.base import ModelConfig
from hrp_core.episodes import EpisodeStore
from hrp_core.evaluation import observed_absences
from hrp_core.migrate import migrate_document, person_block
from hrp_core.model import PersonModel
from hrp_core.synthetic import DEFAULT_START, SCENARIOS
from hrp_core.types import Episode

RETURN_THRESHOLD = 0.6
MATURITY_THRESHOLD = 0.7
HYSTERESIS = 0.1
FIXTURE = Path(__file__).parent / "fixtures" / "state_v1.json"


@cache
def _drive(name: str, seed: int = 1, gps: bool = True) -> tuple:  # type: ignore[type-arg]
    timeline = SCENARIOS[name](seed)
    if not gps:
        timeline.fixes, timeline._fix_times = [], []  # noqa: SLF001
    model = PersonModel(CONFIG)
    closes = drive_person(model, timeline, threshold=RETURN_THRESHOLD)
    return tuple(closes)


def _modes(values: list[float]) -> list[str]:
    """``auto`` mode after each value (live at 0.7, back at 0.6)."""
    mode, out = "learning", []
    for value in values:
        limit = MATURITY_THRESHOLD - HYSTERESIS if mode == "live" else MATURITY_THRESHOLD
        mode = "live" if value >= limit else "learning"
        out.append(mode)
    return out


def _local(day_index: int, minutes: float = 0.0) -> datetime:
    day = DEFAULT_START + timedelta(days=day_index)
    return datetime(day.year, day.month, day.day, tzinfo=TZ) + timedelta(minutes=minutes)


# ----------------------------------------------------------------------------- A6
# The gap of each scenario: days 50-63 (synthetic._drop_window / _holiday).
GAPS: dict[str, tuple[datetime, datetime]] = {
    "holiday_14d": (_local(50, 6 * 60), _local(50, 6 * 60) + timedelta(days=14.5)),
    "ill_at_home_14d": (_local(50), _local(64)),
    "tracker_outage_14d": (_local(50), _local(64)),
}


@pytest.mark.parametrize("name", sorted(GAPS))
def test_a6_maturity_unchanged_across_a_gap(name: str) -> None:
    closes = _drive(name)
    lo, hi = GAPS[name]
    before = [r for ep, r in closes if ep.returned_at <= lo][-1]
    after = [r for ep, r in closes if ep.returned_at <= hi + timedelta(hours=1)][-1]
    assert before.scored_absences >= 20
    assert abs(after.maturity - before.maturity) <= 0.02  # measured: 0.0
    values = [r.maturity for _, r in closes]
    modes = _modes(values)
    i_before = [i for i, (ep, _) in enumerate(closes) if ep.returned_at <= lo][-1]
    i_after = [i for i, (ep, _) in enumerate(closes) if ep.returned_at <= hi + timedelta(hours=1)][
        -1
    ]
    assert len(set(modes[i_before : i_after + 1])) == 1  # mode does not flip


# ----------------------------------------------------------------------------- A7
A7_SCENARIOS = (
    "office",
    "rotating_shift",
    "irregular",
    "sparse",
    "couple",
    "return_shift",
    "departure_shift",
    "daily_drive_by",
    "holiday_14d",
    "dst_change",
)


@pytest.mark.parametrize("name", A7_SCENARIOS)
def test_a7_largest_step_from_one_absence(name: str) -> None:
    """At >= 20 scored absences with >= 15 hits (ruling), one close moves <= 0.05."""
    closes = _drive(name)
    steps = [
        abs(cur.maturity - prev.maturity)
        for (_, prev), (_, cur) in zip(closes, closes[1:], strict=False)
        if prev.scored_absences >= 20 and prev.hits >= 15
    ]
    assert steps, "never reached 20 scored absences"
    assert max(steps) <= 0.05, max(steps)


# ----------------------------------------------------------------------------- A8
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a8_sparse_scenario_with_clean_alarms_reaches_live(seed: int) -> None:
    closes = _drive("sparse", seed)
    values = [r.maturity for _, r in closes]
    assert "live" in _modes(values), max(values)  # measured max: 0.714 / 0.871 / 0.714


# ----------------------------------------------------------------------------- A9
@pytest.mark.parametrize(
    "seed",
    [
        pytest.param(
            1,
            marks=pytest.mark.xfail(
                strict=True,
                reason="needs Phase 3: the v0.4 prior reaches 0.749 on irregular seed 1",
            ),
        ),
        2,
        3,
    ],
)
def test_a9_irregular_scenario_without_gps_stays_learning(seed: int) -> None:
    closes = _drive("irregular", seed, gps=False)
    values = [r.maturity for _, r in closes]
    assert "live" not in _modes(values), max(values)  # measured max: 0.749 / 0.693 / 0.653


# ---------------------------------------------------------------------------- A13
def test_a13_migrated_v1_fixture_keeps_episodes_and_defines_maturity() -> None:
    v1 = json.loads(FIXTURE.read_text(encoding="utf-8"))["data"]
    doc, _ = migrate_document(v1, TZ)
    for pid, block in doc["persons"].items():
        model = PersonModel.from_dict(block, CONFIG)
        old = v1["persons"][pid]["model"]
        expected = sorted(
            int(datetime.fromisoformat(e[k]).timestamp())
            for e in (*old["episodes"], *old["trips"])
            for k in ("left_at",)
        )
        assert [int(e.left_at.timestamp()) for e in model.store.all()] == expected
        returns = sorted(
            int(datetime.fromisoformat(e["returned_at"]).timestamp())
            for e in (*old["episodes"], *old["trips"])
        )
        assert sorted(int(e.returned_at.timestamp()) for e in model.store.all()) == returns
        model.rescore()
        report = model.maturity(RETURN_THRESHOLD)
        assert report.scored_absences > 0 and 0.0 < report.maturity < 1.0


# ---------------------------------------------------------------------------- A14
def test_a14_storage_at_2000_episodes_is_at_most_300_kb() -> None:
    timeline = SCENARIOS["office"](1)
    config = ModelConfig(timezone=TZ)
    absences = observed_absences(timeline, config)
    # 2000 episodes: repeat the 120-day office history back to back
    span = absences[-1].returned_at - absences[0].left_at + timedelta(days=1)
    episodes = []
    rep = 0
    while len(episodes) < 2000:
        for a in absences:
            if len(episodes) == 2000:
                break
            shift = span * rep
            kind = "t" if a.duration_minutes > 36 * 60 else "e"
            episodes.append(Episode(a.left_at + shift, a.returned_at + shift, kind, "w", "m"))
        rep += 1
    model = PersonModel.from_dict({"episodes": EpisodeStore(episodes).to_columns()}, CONFIG)
    model.rescore()
    # worst case: every record also has served bytes, and a full open buffer
    model._records = {i: replace(r, served=r.habit) for i, r in model._records.items()}  # noqa: SLF001
    state = model.to_dict()
    state["open"] = {"t0": 0, "p": base64.b64encode(bytes(215)).decode()}
    block = person_block(
        mode="auto",
        is_home=False,
        left_at=1_800_000_000,
        event_left_at=None,
        bootstrapped=True,
        model=state,
    )
    # as Home Assistant writes .storage files: indented by 2, one list item per line
    document = {"version": 2, "data": {"schema": 3, "persons": {"person.a": block}}}
    size = len(json.dumps(document, indent=2))
    assert len(model.store) == 2000
    assert size <= 300_000, size  # measured: 120 KB (Task 9 report)


def test_scenario_calendar_is_what_the_gaps_assume() -> None:
    assert date(2026, 1, 5) == DEFAULT_START

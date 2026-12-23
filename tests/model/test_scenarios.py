"""Acceptance scenarios of spec §5.4 (A1-A3, A5-A9, A13-A16).

A6-A9 and A16: each scenario is driven like the coordinator
(``model_helpers.drive_person``): the reported transitions, a prediction every 10
minutes while away, the landmark of each step, and the maturity after every closed
absence. Default options: return threshold 0.6, maturity threshold 0.7 with hysteresis
0.1. A1-A3 and A5: the prequential habit replay of ``hrp_core.evaluation`` (seed 1
here; ``scripts/evaluate.py --check thresholds`` runs seeds 1-3 in CI).
"""

from __future__ import annotations

import base64
import json
import statistics
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path

import legacy_prior
import pytest
from model_helpers import CONFIG, TZ, drive_person

from hrp_core.base import ModelConfig, ModelInput
from hrp_core.episodes import EpisodeStore
from hrp_core.evaluation import (
    HabitPrior,
    Homeward,
    acceptance,
    observed_absences,
    replay,
)
from hrp_core.migrate import migrate_document, person_block
from hrp_core.model import PersonModel
from hrp_core.synthetic import DEFAULT_START, SCENARIOS
from hrp_core.types import Episode

RETURN_THRESHOLD = 0.6
MATURITY_THRESHOLD = 0.7
HYSTERESIS = 0.1
FIXTURE = Path(__file__).parent / "fixtures" / "state_v1.json"


# Served probabilities that differ from F(H) of the served distribution (A16), per
# driven scenario; filled by ``_drive``.
A16_MISMATCHES: dict[tuple[str, int, bool], tuple[int, int]] = {}


@cache
def _drive(name: str, seed: int = 1, gps: bool = True) -> tuple:  # type: ignore[type-arg]
    timeline = SCENARIOS[name](seed)
    if not gps:
        timeline.fixes, timeline._fix_times = [], []  # noqa: SLF001
    model = PersonModel(CONFIG)
    steps = bad = 0
    predict = model.predict

    def checked(inp: ModelInput):  # type: ignore[no-untyped-def]
        nonlocal steps, bad
        pred = predict(inp)
        if not pred.is_home:
            steps += 1
            bad += pred.probability != pred.distribution.cdf(CONFIG.horizon_minutes)
        return pred

    model.predict = checked  # type: ignore[method-assign]
    closes = drive_person(model, timeline, threshold=RETURN_THRESHOLD)
    A16_MISMATCHES[(name, seed, gps)] = (bad, steps)
    return tuple(closes)


@cache
def _habit_replays(seed: int = 1) -> dict[str, list]:  # type: ignore[type-arg]
    """Prequential habit replay of every scenario: the ensemble against v0.4."""
    out = {}
    for name, make in SCENARIOS.items():
        tl = make(seed)
        predictors = {
            "homeward": Homeward(tz=tl.tz),
            "v0.4": HabitPrior(legacy_prior, tz=tl.tz),
        }
        out[name] = replay(observed_absences(tl, ModelConfig(timezone=tl.tz)), predictors)
    return out


@cache
def _checks() -> dict[tuple[str, str], object]:
    return {(c.id, c.scope): c for c in acceptance(_habit_replays())}


# ------------------------------------------------------------------------ A1-A3, A5
# With eta = 2 (Task 13 ruling) every scenario meets the plain bound, the habit-change
# ones included (seeds 1-3: return_shift 0.0559 vs limit 0.0561, departure_shift 0.0421
# vs 0.0432).
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_a1_brier_per_scenario_against_v04(name: str) -> None:
    c = _checks()[("A1", name)]
    assert c.ok, (c.value, c.reference, c.limit)  # type: ignore[attr-defined]


def test_a2_pooled_brier_against_v04() -> None:
    c = _checks()[("A2", "pooled")]
    assert c.ok, (c.value, c.reference, c.limit)  # type: ignore[attr-defined]


def test_a3_return_shift_weeks_7_to_12() -> None:
    c = _checks()[("A3", "return_shift")]
    assert c.ok, (c.value, c.reference, c.limit)  # type: ignore[attr-defined]


# Per bin |p - o| <= max(0.10, v0.4's gap in the bin + 0.01) (Task 13 ruling): the
# synthetic returns are more regular than any smoothed habit (v0.4 included) says.
def test_a5_reliability_bins_with_100_entries() -> None:
    bins = [c for (cid, _), c in _checks().items() if cid == "A5"]
    assert len(bins) >= 3
    bad = [(c.scope, c.value, c.reference) for c in bins if not c.ok]  # type: ignore[attr-defined]
    assert not bad, bad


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
A8_MARGIN = 0.03  # Phase 3 exit gate: live with room to spare, not by a hair


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a8_sparse_scenario_with_clean_alarms_reaches_live(seed: int) -> None:
    closes = _drive("sparse", seed)
    values = [r.maturity for _, r in closes]
    assert "live" in _modes(values), max(values)
    assert max(values) >= MATURITY_THRESHOLD + A8_MARGIN, max(values)


# ----------------------------------------------------------------------------- A9
# A9's intent: a person who is not predictable never goes live. "unpredictable" leaves at
# uniform times of day for log-uniform 20 min - 10 h, without GPS.
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a9_unpredictable_person_stays_learning(seed: int) -> None:
    closes = _drive("unpredictable", seed)
    values = [r.maturity for _, r in closes]
    assert closes[-1][1].scored_absences >= 20
    assert "live" not in _modes(values), max(values)


# "irregular" (errands of 20 min - 4 h, 15 % of 4-10 h, between 06:00 and 22:00) turned
# out to be predictable from the duration alone: without GPS the ensemble moves its
# weight to the duration expert and 38 of its 46 alarms are right (seed 1, maturity
# 0.732; seed 2 0.701; seed 3 0.538). Going live there is the correct output (Task 13
# ruling), so the row is informational: printed, not enforced.
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a9_irregular_without_gps_is_informational(seed: int) -> None:
    closes = _drive("irregular", seed, gps=False)
    values = [r.maturity for _, r in closes]
    best = max(closes, key=lambda c: c[1].maturity)[1]
    print(
        f"A9 info irregular seed {seed}: max maturity {best.maturity:.3f} "
        f"(hits {best.hits}, false alarms {best.false_alarms}, "
        f"scored {best.scored_absences}), modes {sorted(set(_modes(values)))}"
    )
    assert values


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


# ---------------------------------------------------------------------------- A15
def test_a15_predict_at_2000_episodes_median_at_most_20_ms() -> None:
    """Every update of an absence predicts; the median over four absences."""
    timeline = SCENARIOS["office"](1)
    absences = observed_absences(timeline, CONFIG)
    span = absences[-1].returned_at - absences[0].left_at + timedelta(days=1)
    episodes, rep = [], 0
    while len(episodes) < 2000:
        for a in absences[: 2000 - len(episodes)]:
            kind = "t" if a.duration_minutes > 36 * 60 else "e"
            episodes.append(
                Episode(a.left_at + span * rep, a.returned_at + span * rep, kind, "w", "m")
            )
        rep += 1
    model = PersonModel.from_dict({"episodes": EpisodeStore(episodes).to_columns()}, CONFIG)
    assert len(model.store) == 2000
    last = max(e.returned_at for e in model.store.all())
    times = []
    for k in range(4):
        left = last + timedelta(days=k, hours=2)
        for i in range(1, 61):
            inp = ModelInput(now=left + timedelta(minutes=5 * i), is_home=False, left_at=left)
            start = time.process_time()
            model.predict(inp)
            times.append(time.process_time() - start)
    median_ms = statistics.median(times) * 1000
    assert median_ms <= 20.0, median_ms


# ---------------------------------------------------------------------------- A16
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_a16_published_probability_is_f_of_h(name: str) -> None:
    _drive(name)
    bad, steps = A16_MISMATCHES[(name, 1, True)]
    assert steps > 100 and bad == 0, (bad, steps)


def test_scenario_calendar_is_what_the_gaps_assume() -> None:
    assert date(2026, 1, 5) == DEFAULT_START

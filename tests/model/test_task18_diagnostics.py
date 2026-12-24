"""Task 18 (Phase 5): the model side of the diagnostics (reliability table, day types)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from model_helpers import CONFIG

from hrp_core import PersonModel
from hrp_core.base import PresenceTransition
from hrp_core.maturity import reliability
from hrp_core.scoring import ScoreRecord, encode_served
from hrp_core.types import Episode

LEFT = datetime(2026, 9, 1, 8, tzinfo=UTC)


def _episode(minutes: int, kind: str = "e") -> Episode:
    return Episode(LEFT, LEFT + timedelta(minutes=minutes), kind, "w", "l")


def test_reliability_pairs_each_landmark_with_its_outcome() -> None:
    # 120 min away: landmarks at 10..110 min; within 90 min of the return from 30 min on
    ep = _episode(120)
    rec = ScoreRecord(int(LEFT.timestamp()), 11, 0.0, 0.0, served=encode_served([0.5] * 11))
    table = reliability([rec], [ep], horizon_min=90)
    assert set(table) == {"served", "habit"}
    served = table["served"]
    assert len(served) == 7
    busy = [b for b in served if b["n"]]
    assert len(busy) == 1
    assert busy[0]["n"] == 11
    assert busy[0]["predicted"] == 0.5
    assert busy[0]["observed"] == round(9 / 11, 3)
    assert busy[0]["lower"] <= 0.5 < busy[0]["upper"]
    assert all(b["n"] == 0 for b in table["habit"])  # no habit bytes in this record


def test_reliability_uses_the_habit_bytes_and_skips_records_without_episode() -> None:
    ep = _episode(120)
    rec = ScoreRecord(int(LEFT.timestamp()), 11, 0.0, 0.0, habit=encode_served([1.0] * 11))
    orphan = ScoreRecord(int(LEFT.timestamp()) + 3600, 1, 0.0, 0.0, habit=b"\x00")
    table = reliability([rec, orphan], [ep], horizon_min=90)
    last = table["habit"][-1]
    assert last["n"] == 11 and last["predicted"] == 1.0
    assert sum(b["n"] for b in table["habit"]) == 11
    assert sum(b["n"] for b in table["served"]) == 0


def test_reliability_ignores_trips_and_excluded_absences() -> None:
    for kind in ("t", "x"):
        ep = _episode(120, kind)
        rec = ScoreRecord(int(LEFT.timestamp()), 11, 0.0, 0.0, served=encode_served([0.5] * 11))
        table = reliability([rec], [ep], horizon_min=90)
        assert sum(b["n"] for b in table["served"]) == 0


def test_model_diagnostics_day_types_and_set_aside_records() -> None:
    model = PersonModel(CONFIG)
    diag = model.diagnostics()
    assert diag["day_types"] == {"stored": {"w": 0, "r": 0}, "departure": None}
    assert diag["set_aside_records"] == 0
    assert len(diag["reliability"]["served"]) == 7
    # an absence in progress on a Saturday: its departure is a rest day
    saturday = datetime(2026, 9, 5, 9, tzinfo=UTC)
    model.observe_transition(PresenceTransition(saturday - timedelta(hours=1), True))
    model.observe_transition(PresenceTransition(saturday, False))
    assert model.diagnostics()["day_types"]["departure"] == "r"

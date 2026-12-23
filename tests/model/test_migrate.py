"""Stored state v1 (v0.4) -> schema v3, loaded by ``PersonModel``."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hrp_core import ModelConfig, ModelInput, PresenceTransition
from hrp_core.daytype import day_type
from hrp_core.episodes import EpisodeStore
from hrp_core.migrate import (
    SCHEMA_V3,
    migrate_document,
    migrate_person,
    person_block,
)
from hrp_core.model import PersonModel
from hrp_core.types import Episode

TZ = ZoneInfo("Europe/Rome")
FIXTURE = Path(__file__).parent / "fixtures" / "state_v1.json"


@pytest.fixture(scope="module")
def v1_doc() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["data"]


def _secs(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp())


def _instant(value: float | None) -> datetime | None:
    return None if value is None else datetime.fromtimestamp(value, UTC)


def _iso_instant(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


# ------------------------------------------------------------------ document


def test_fixture_is_a_v1_store_with_two_trips_and_a_full_log(v1_doc: dict) -> None:
    model = v1_doc["persons"]["person.a"]["model"]
    assert len(model["trips"]) == 2
    assert len(model["log"]["resolved"]["ts"]) == 3000


def test_document_is_v3_and_every_person_migrated(v1_doc: dict) -> None:
    doc, _warnings = migrate_document(v1_doc, TZ)
    assert doc["schema"] == SCHEMA_V3 == 3
    assert set(doc["persons"]) == set(v1_doc["persons"])  # configured or not


def test_episode_and_trip_timestamps_identical(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    for pid, v1 in v1_doc["persons"].items():
        cols = doc["persons"][pid]["episodes"]
        got = set(zip(cols["l"], cols["r"], cols["k"], strict=True))
        want = {
            (_secs(e["left_at"]), _secs(e["returned_at"]), "e") for e in v1["model"]["episodes"]
        }
        want |= {(_secs(e["left_at"]), _secs(e["returned_at"]), "t") for e in v1["model"]["trips"]}
        assert got == want
        assert len(cols["l"]) == len(v1["model"]["episodes"]) + len(v1["model"]["trips"])
        assert cols["l"] == sorted(cols["l"])


def test_trips_get_kind_t_and_everything_is_source_m(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    cols = doc["persons"]["person.a"]["episodes"]
    assert cols["k"].count("t") == 2
    assert set(cols["k"]) == {"e", "t"}
    assert set(cols["src"]) == {"m"}
    store = EpisodeStore.from_columns(cols)  # valid columns
    trips = [e for e in store.all() if e.kind == "t"]
    assert all(e.duration > timedelta(hours=36) for e in trips)


def test_presence_and_mode_preserved(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    for pid, v1 in v1_doc["persons"].items():
        v3 = doc["persons"][pid]
        assert v3["mode"] == v1["mode"]
        assert v3["bootstrapped"] == v1["bootstrapped"]
        presence = v3["presence"]
        assert presence["is_home"] is v1["is_home"]
        assert _instant(presence["left_at"]) == _iso_instant(v1["left_at"])
        assert _instant(presence["event_left_at"]) == _iso_instant(v1["event_left_at"])
    # sub-second precision of the presence timestamps survives
    a = doc["persons"]["person.a"]["presence"]["left_at"]
    assert (
        _instant(a).microsecond
        == _iso_instant(v1_doc["persons"]["person.a"]["left_at"]).microsecond
        != 0
    )


def test_log_and_calibration_dropped_with_a_warning(v1_doc: dict) -> None:
    doc, warnings = migrate_document(v1_doc, TZ)
    a = doc["persons"]["person.a"]
    assert not {"model", "log", "calibrator", "segments", "calib_pending"} & set(a)
    assert any("person.a" in w and "3000" in w and "log" in w for w in warnings)
    assert json.dumps(doc)  # JSON-safe


def test_day_type_weekday_weekend_and_holiday_flag() -> None:
    monday = datetime(2026, 3, 2, 7, 0, tzinfo=TZ)
    saturday = datetime(2026, 3, 7, 7, 0, tzinfo=TZ)
    assert day_type(monday, TZ) == "w"
    assert day_type(saturday, TZ) == "r"
    assert day_type(monday, TZ, is_holiday=True) == "r"
    # local weekday, not UTC: Monday 00:30 in Rome is Sunday in UTC
    early_monday = datetime(2026, 3, 1, 23, 30, tzinfo=UTC)
    assert day_type(early_monday, TZ) == "w"


def test_day_type_column_follows_departure_weekday(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    store = EpisodeStore.from_columns(doc["persons"]["person.a"]["episodes"])
    for ep in store.all():
        assert ep.day_type == ("r" if ep.left_at.astimezone(TZ).weekday() >= 5 else "w")


def test_model_not_a_dict_yields_warning_and_empty_person(v1_doc: dict) -> None:
    v1 = copy.deepcopy(v1_doc)
    v1["persons"]["person.b"]["model"] = "garbage"
    doc, warnings = migrate_document(v1, TZ)
    b = doc["persons"]["person.b"]
    assert b["episodes"]["l"] == []
    assert b["bootstrapped"] is False  # history is rebuilt from the recorder
    assert b["mode"] == "live"  # independent of the model
    assert any("person.b" in w for w in warnings)
    ref, _ = migrate_document(v1_doc, TZ)
    assert doc["persons"]["person.a"] == ref["persons"]["person.a"]


@pytest.mark.parametrize("block", [None, "x", 3, []])
def test_person_block_not_a_dict(block) -> None:
    doc, warnings = migrate_document({"schema": 1, "persons": {"person.z": block}}, TZ)
    z = doc["persons"]["person.z"]
    assert z["episodes"]["l"] == [] and z["presence"]["is_home"] is None
    assert warnings


def test_malformed_episode_skipped_with_warning(v1_doc: dict) -> None:
    v1 = copy.deepcopy(v1_doc["persons"]["person.b"])
    n = len(v1["model"]["episodes"])
    v1["model"]["episodes"][0] = {"left_at": "nope"}
    v1["model"]["episodes"][1]["returned_at"] = "2020-01-01T00:00:00+00:00"  # before left_at
    warnings: list[str] = []
    v3 = migrate_person(v1, TZ, warnings, person_id="person.b")
    assert len(v3["episodes"]["l"]) == n - 2
    assert any("2" in w and "person.b" in w for w in warnings)


@pytest.mark.parametrize("doc", [None, [], {"persons": "x"}, {"schema": 1}])
def test_unreadable_document_yields_empty_v3(doc) -> None:
    out, _warnings = migrate_document(doc, TZ)
    assert out == {"schema": 3, "persons": {}}


def test_empty_model_dict() -> None:
    v3 = migrate_person({"model": {}, "mode": "auto", "is_home": True}, TZ)
    assert v3["episodes"]["l"] == [] and v3["presence"]["is_home"] is True


# ------------------------------------------------- migrated person -> PersonModel


def _model(v3: dict) -> PersonModel:
    return PersonModel.from_dict(v3, ModelConfig(timezone=TZ))


def _v1_list(items: list[dict]) -> list[tuple[int, int, int, bool]]:
    """``(left, returned, weekday, holiday)`` of a v1 episode list."""
    return [
        (_secs(e["left_at"]), _secs(e["returned_at"]), e["weekday"], e["is_holiday"]) for e in items
    ]


def _store_list(model: PersonModel, kind: str) -> list[tuple[int, int, int, bool]]:
    out = []
    for e in model.store.all():
        if e.kind == kind:
            local = e.left_at.astimezone(TZ)
            holiday = e.day_type == "r" and local.weekday() < 5
            out.append(
                (
                    int(e.left_at.timestamp()),
                    int(e.returned_at.timestamp()),
                    local.weekday(),
                    holiday,
                )
            )
    return out


def test_migrated_person_loads_with_the_v1_episode_lists(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    v1 = v1_doc["persons"]["person.a"]["model"]
    model = _model(doc["persons"]["person.a"])
    model.predict(ModelInput(now=datetime(2026, 6, 1, tzinfo=UTC), is_home=True, left_at=None))
    assert _store_list(model, "e") == _v1_list(v1["episodes"])
    assert _store_list(model, "t") == _v1_list(v1["trips"])
    away_since = datetime.fromisoformat(v1["away_since"]).replace(microsecond=0)
    assert model.away_since == away_since  # absence in progress
    assert not model.gps.calibrator.has_observations()  # D2: GPS calibration restarts
    assert model.records() == []  # rebuilt by the habit replay (rescore)
    assert model.rescore() > 0 and model.maturity(0.6).scored_absences > 0


def test_habit_view_skips_excluded_and_keeps_holiday_flag() -> None:
    monday = datetime(2026, 3, 2, 8, 0, tzinfo=TZ)
    store = EpisodeStore()
    store.add(Episode(monday, monday + timedelta(hours=9), "e", "r", "m"))  # holiday
    store.add(
        Episode(monday + timedelta(days=1), monday + timedelta(days=1, hours=2), "x", "w", "m")
    )
    v3 = migrate_person({"model": {}}, TZ)
    v3["episodes"] = store.to_columns()
    model = _model(v3)
    now = monday + timedelta(days=3)
    model.predict(ModelInput(now=now, is_home=False, left_at=now - timedelta(hours=1)))
    habit = model._habit_of_store()  # noqa: SLF001
    assert len(habit) == 1  # the excluded absence is not in the habits
    assert _store_list(model, "e") == [
        (int(monday.timestamp()), int(monday.timestamp()) + 9 * 3600, 0, True)
    ]


def test_corrupt_columns_raise_value_error() -> None:
    v3 = migrate_person({"model": {}}, TZ)
    v3["episodes"] = {"v": 1, "l": "broken"}
    with pytest.raises(ValueError):
        _model(v3)


def test_migrated_pending_arrival_survives_as_absence_block(v1_doc: dict) -> None:
    v1 = copy.deepcopy(v1_doc["persons"]["person.a"])
    left = datetime.fromisoformat(v1["model"]["away_since"])
    arrived = left + timedelta(hours=2)
    v1["model"].update(
        is_home=True, away_since=None, arrival=[arrived.isoformat(), left.isoformat(), False]
    )
    v3 = migrate_person(v1, TZ)
    assert v3["absence"]["arrival"] == [int(arrived.timestamp()), int(left.timestamp()), False]
    model = _model(v3)
    # a quick new departure continues the absence of the v0.4 runtime
    model.observe_transition(PresenceTransition(arrived + timedelta(minutes=2), False))
    assert model.away_since == left.replace(microsecond=0)


def test_migrated_mid_blip_drops_the_v04_closed_episode_and_closes_once(v1_doc: dict) -> None:
    """v0.4 appended the absence at the arrival; the blip continues it: no stale row."""
    v1 = copy.deepcopy(v1_doc["persons"]["person.a"])
    left = datetime.fromisoformat(v1["model"]["away_since"])
    arrived = left + timedelta(hours=3)
    v1["model"]["episodes"].append(
        {
            "left_at": left.isoformat(),
            "returned_at": arrived.isoformat(),
            "weekday": left.weekday(),
            "is_holiday": False,
        }
    )
    v1["model"].update(
        is_home=True, away_since=None, arrival=[arrived.isoformat(), left.isoformat(), False]
    )
    v1["is_home"] = True
    model = _model(migrate_person(v1, TZ))
    model.rescore()
    before = model.episode_counts()["e"]
    key = int(left.timestamp())

    def rows() -> list[Episode]:
        return [e for e in model.store.all() if int(e.left_at.timestamp()) == key]

    assert [e.source for e in rows()] == ["m"]
    model.observe_transition(PresenceTransition(arrived + timedelta(minutes=2), False))
    assert model.away_since == left.replace(microsecond=0)
    assert rows() == []  # the absence is open again
    assert key not in {r.index for r in model.records()}
    back = (arrived + timedelta(hours=1)).replace(microsecond=0)
    model.observe_transition(PresenceTransition(back, True))
    closed = model.resolve(back + timedelta(minutes=6), True)
    assert closed is not None and closed.returned_at == back
    assert [(e.source, e.returned_at) for e in rows()] == [("l", back)]
    assert model.episode_counts()["e"] == before


def test_no_legacy_block_is_written(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    for person in doc["persons"].values():
        assert "legacy" not in person
        assert set(person) == {"mode", "presence", "bootstrapped", "episodes", "absence"}
    block = person_block(
        mode="auto",
        is_home=None,
        left_at=None,
        event_left_at=None,
        bootstrapped=False,
        model=PersonModel(ModelConfig(timezone=TZ)).to_dict(),
    )
    assert "legacy" not in block and json.dumps(block)

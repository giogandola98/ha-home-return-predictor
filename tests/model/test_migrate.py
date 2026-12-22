"""Stored state v1 (v0.4) -> schema v3, and the interim v0.4 runtime adapter."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hrp_core import KernelBayesReturnModel, ModelConfig, PresenceTransition
from hrp_core.episodes import EpisodeStore
from hrp_core.migrate import (
    SCHEMA_V3,
    day_type,
    legacy_model_dict,
    legacy_state,
    migrate_document,
    migrate_person,
    person_block,
    sync_episode_columns,
)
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


# ------------------------------------------------------------------ adapter


def _model(v3: dict) -> KernelBayesReturnModel:
    return KernelBayesReturnModel.from_dict(legacy_model_dict(v3, TZ), ModelConfig(timezone=TZ))


def test_legacy_model_dict_round_trips_the_v1_model(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    v1_model = KernelBayesReturnModel.from_dict(
        v1_doc["persons"]["person.a"]["model"], ModelConfig(timezone=TZ)
    )
    model = _model(doc["persons"]["person.a"])

    def key(eps):
        return [
            (int(e.left_at.timestamp()), int(e.returned_at.timestamp()), e.weekday, e.is_holiday)
            for e in eps
        ]

    assert key(model.episodes()) == key(v1_model.episodes())
    assert key(model.trips()) == key(v1_model.trips())
    assert model.away_since == v1_model.away_since  # absence in progress, exact
    assert model._log.resolved == [] and model._log.pending == []
    assert not model.calibrator.has_observations()


def test_legacy_model_dict_skips_excluded_and_keeps_holiday_flag() -> None:
    monday = datetime(2026, 3, 2, 8, 0, tzinfo=TZ)
    store = EpisodeStore()
    store.add(Episode(monday, monday + timedelta(hours=9), "e", "r", "m"))  # holiday
    store.add(
        Episode(monday + timedelta(days=1), monday + timedelta(days=1, hours=2), "x", "w", "m")
    )
    v3 = migrate_person({"model": {}}, TZ)
    v3["episodes"] = store.to_columns()
    data = legacy_model_dict(v3, TZ)
    assert len(data["episodes"]) == 1 and data["trips"] == []
    assert data["episodes"][0]["weekday"] == 0 and data["episodes"][0]["is_holiday"] is True


def test_legacy_model_dict_of_corrupt_columns_is_empty() -> None:
    v3 = migrate_person({"model": {}}, TZ)
    v3["episodes"] = {"v": 1, "l": "broken"}
    data = legacy_model_dict(v3, TZ)
    assert data["episodes"] == [] and data["trips"] == []


# ------------------------------------------------------------------ save path


def _cols(*rows: tuple[datetime, float, str, str]) -> dict:
    store = EpisodeStore()
    for left, hours, kind, src in rows:
        store.add(Episode(left, left + timedelta(hours=hours), kind, "w", src))
    return store.to_columns()


def _snapshot(model: KernelBayesReturnModel) -> dict:
    return model.to_dict()


def test_sync_appends_new_live_episode_and_keeps_migrated_sources(v1_doc: dict) -> None:
    doc, _ = migrate_document(v1_doc, TZ)
    v3 = doc["persons"]["person.b"]
    model = _model(v3)
    last = max(e.returned_at for e in model.episodes())
    left = last + timedelta(hours=10)
    model.observe_transition(PresenceTransition(left, False))
    model.observe_transition(PresenceTransition(left + timedelta(hours=2), True))
    cols = sync_episode_columns(v3["episodes"], _snapshot(model), TZ)
    assert len(cols["l"]) == len(v3["episodes"]["l"]) + 1
    assert cols["src"] == "m" * len(v3["episodes"]["l"]) + "l"
    assert cols["l"][-1] == int(left.timestamp())


def test_sync_keeps_episodes_the_v04_model_pruned() -> None:
    t0 = datetime(2026, 1, 5, 8, tzinfo=UTC)
    stored = _cols((t0, 2, "e", "m"), (t0 + timedelta(days=1), 2, "e", "m"))
    model = KernelBayesReturnModel(ModelConfig(timezone=TZ))
    snap = model.to_dict()
    snap["episodes"] = [  # the first one aged out of the model
        {
            "left_at": (t0 + timedelta(days=1)).isoformat(),
            "returned_at": (t0 + timedelta(days=1, hours=2)).isoformat(),
            "weekday": 1,
            "is_holiday": False,
        }
    ]
    cols = sync_episode_columns(stored, snap, TZ)
    assert cols["l"] == stored["l"] and cols["src"] == "mm"


def test_sync_drops_the_fragment_of_a_home_blip() -> None:
    """A save between the arrival and the blip departure must not leave a fragment."""
    model = KernelBayesReturnModel(ModelConfig(timezone=TZ))
    left = datetime(2026, 3, 2, 8, tzinfo=UTC)
    model.observe_transition(PresenceTransition(left, False))
    model.observe_transition(PresenceTransition(left + timedelta(hours=3), True))
    cols = sync_episode_columns(EpisodeStore().to_columns(), model.to_dict(), TZ)
    assert len(cols["l"]) == 1  # saved while the arrival was pending
    model.observe_transition(PresenceTransition(left + timedelta(hours=3, minutes=2), False))
    cols = sync_episode_columns(cols, model.to_dict(), TZ)
    model.observe_transition(PresenceTransition(left + timedelta(hours=5), True))
    cols = sync_episode_columns(cols, model.to_dict(), TZ)
    assert cols["l"] == [int(left.timestamp())]
    assert cols["r"] == [int((left + timedelta(hours=5)).timestamp())]


def test_sync_keeps_excluded_episodes() -> None:
    t0 = datetime(2026, 1, 5, 8, tzinfo=UTC)
    stored = _cols((t0, 2, "e", "m"), (t0 + timedelta(days=1), 2, "x", "m"))
    model = KernelBayesReturnModel.from_dict(
        legacy_model_dict({"episodes": stored}, TZ), ModelConfig(timezone=TZ)
    )
    cols = sync_episode_columns(stored, model.to_dict(), TZ)
    assert cols["k"] == "ex" and cols["ok"] == "-e"


def test_sync_drops_the_blip_fragment_when_the_model_is_otherwise_empty_and_restarts() -> None:
    """Review repro: a fragment saved before the blip must not come back after a restart."""
    config = ModelConfig(timezone=TZ)
    model = KernelBayesReturnModel(config)
    left = datetime(2026, 3, 2, 8, tzinfo=UTC)
    model.observe_transition(PresenceTransition(left, False))
    model.observe_transition(PresenceTransition(left + timedelta(hours=3), True))
    cols = sync_episode_columns(EpisodeStore().to_columns(), model.to_dict(), TZ)
    model.observe_transition(PresenceTransition(left + timedelta(hours=3, minutes=2), False))
    snap = model.to_dict()
    cols = sync_episode_columns(cols, snap, TZ)
    assert cols["l"] == []  # the absence is open again: no closed episode for it
    # restart
    person = person_block(
        mode="auto",
        is_home=False,
        left_at=int(left.timestamp()),
        event_left_at=None,
        bootstrapped=True,
        episodes=cols,
        legacy=legacy_state(snap),
    )
    restarted = KernelBayesReturnModel.from_dict(legacy_model_dict(person, TZ), config)
    assert restarted.episodes() == []
    assert restarted.away_since == left
    restarted.observe_transition(PresenceTransition(left + timedelta(hours=5), True))
    cols = sync_episode_columns(cols, restarted.to_dict(), TZ)
    assert cols["l"] == [int(left.timestamp())]
    assert cols["r"] == [int((left + timedelta(hours=5)).timestamp())]

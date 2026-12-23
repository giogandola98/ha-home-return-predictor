"""Prequential evaluation harness: replay, metrics, baselines and the evaluate script."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import legacy_prior
import pytest

from hrp_core import evaluation
from hrp_core.base import AbsenceEpisode, ModelConfig
from hrp_core.episodes import make_episode
from hrp_core.evaluation import (
    EpisodeResult,
    Metrics,
    PreHeatKNN,
    baseline_predictors,
    load_storage,
    observed_absences,
    replay,
    resolve_timezone,
    summarize,
)
from hrp_core.synthetic import DEFAULT_TZ, SCENARIOS, _local

ROOT = Path(__file__).resolve().parents[2]
HORIZON = 90.0


def _daily(n: int, start: date = date(2026, 1, 5)) -> list[AbsenceEpisode]:
    """``n`` daily absences 08:00-17:00 (+ k minutes, so durations differ)."""
    out = []
    for i in range(n):
        day = start + timedelta(days=i)
        out.append(
            make_episode(
                _local(day, 8 * 60, DEFAULT_TZ), _local(day, 17 * 60 + i, DEFAULT_TZ), DEFAULT_TZ
            )
        )
    return out


def _with_trip(n: int = 25) -> list[AbsenceEpisode]:
    eps = _daily(n)
    trip_day = date(2026, 1, 5) + timedelta(days=n)
    trip = make_episode(
        _local(trip_day, 9 * 60, DEFAULT_TZ),
        _local(trip_day + timedelta(days=3), 12 * 60, DEFAULT_TZ),
        DEFAULT_TZ,
    )
    after = _daily(5, trip_day + timedelta(days=4))
    return [*eps, trip, *after]


def _oracle(episodes: list[AbsenceEpisode]):
    by_departure = {e.left_at: e for e in episodes}

    def predict(history, left_at, now) -> float:
        ep = by_departure[left_at]
        return 1.0 if (ep.returned_at - now).total_seconds() / 60.0 <= HORIZON else 0.0

    return predict


def test_perfect_predictor_scores_zero_and_constant_half_scores_quarter() -> None:
    episodes = _daily(25)
    results = replay(
        episodes,
        {"oracle": _oracle(episodes), "half": lambda h, left, now: 0.5},
        warmup=15,
        step_min=10,
        horizon_min=HORIZON,
    )
    assert len(results) == 10 and all(r.scored for r in results)
    assert all(isinstance(r, EpisodeResult) for r in results)
    oracle = summarize(results, "oracle", 0.6)
    assert isinstance(oracle, Metrics)
    assert oracle.brier == 0.0 and oracle.brier_episode == 0.0
    assert oracle.logloss < 1e-3
    assert oracle.hits == 10 and oracle.false_alarms == 0 and oracle.coverage == 1.0
    # the oracle fires as soon as the return is within the horizon: lead ~ 90 min
    assert 80.0 <= oracle.median_lead <= HORIZON
    half = summarize(results, "half", 0.6)
    assert half.brier == pytest.approx(0.25) and half.brier_episode == pytest.approx(0.25)
    assert half.logloss == pytest.approx(math.log(2))
    assert half.hits == 0 and half.coverage == 0.0 and half.median_lead is None


def test_predictions_every_step_from_departure_until_return() -> None:
    episodes = _daily(16)
    (res,) = replay(episodes, {"c": lambda h, left, now: 0.2}, warmup=15, step_min=10)
    ep = episodes[-1]
    assert res.episode == ep
    assert res.times[0] == ep.left_at + timedelta(minutes=10)
    assert all(
        b - a == timedelta(minutes=10) for a, b in zip(res.times, res.times[1:], strict=False)
    )
    assert res.times[-1] < ep.returned_at <= res.times[-1] + timedelta(minutes=10)
    truth = [(ep.returned_at - t).total_seconds() / 60.0 <= 90.0 for t in res.times]
    assert list(res.outcomes) == truth
    assert res.predictions["c"] == tuple(0.2 for _ in res.times)


def test_no_prediction_sees_an_episode_that_ended_after_its_departure() -> None:
    episodes = _with_trip()
    calls = []

    def spy(history, left_at, now) -> float:
        assert left_at < now
        assert list(history) == sorted(history, key=lambda e: e.left_at)
        for ep in history:
            assert ep.returned_at <= left_at, "look-ahead: history holds a later episode"
        current = next(e for e in episodes if e.left_at == left_at)
        assert now < current.returned_at
        # everything that ended before the departure is there
        assert len(history) == sum(1 for e in episodes if e.returned_at <= left_at)
        calls.append(now)
        return 0.5

    results = replay(episodes, {"spy": spy}, warmup=15)
    assert calls and len(calls) == sum(len(r.times) for r in results)


def test_trips_are_returned_unscored_and_ignored_by_the_metrics() -> None:
    episodes = _with_trip()
    results = replay(episodes, {"half": lambda h, left, now: 0.5}, warmup=15)
    trips = [r for r in results if not r.scored]
    assert len(trips) == 1 and trips[0].episode.duration_minutes > 36 * 60
    assert len(results) == 10 + 1 + 5
    # warm-up counts scorable absences only, trips are never in the warm-up
    assert [r.episode for r in results if r.scored] == [*episodes[15:25], *episodes[26:]]
    m = summarize(results, "half", 0.6)
    assert m.n_episodes == 15
    assert m.n_entries == sum(len(r.times) for r in results if r.scored)


def test_alarm_metrics_runs_and_lead() -> None:
    ep = _daily(1)[0]
    times = tuple(ep.left_at + timedelta(minutes=10 * k) for k in range(1, 55))
    outcomes = tuple((ep.returned_at - t).total_seconds() / 60.0 <= 90 for t in times)
    # a false alarm run early, a gap, then a run from 2 h before the return
    probs = []
    for t, _y in zip(times, outcomes, strict=True):
        to_return = (ep.returned_at - t).total_seconds() / 60.0
        probs.append(0.9 if 300 <= to_return <= 330 or to_return <= 120 else 0.1)
    res = EpisodeResult(ep, True, times, outcomes, {"x": tuple(probs)})
    m = summarize([res], "x", 0.6)
    assert m.false_alarms == 1 and m.hits == 1 and m.coverage == 1.0
    first_hit_run = next(
        t
        for t, p in zip(times, probs, strict=True)
        if p >= 0.6 and t > times[0] + timedelta(hours=4)
    )
    assert m.median_lead == pytest.approx((ep.returned_at - first_hit_run).total_seconds() / 60)


def test_reliability_has_seven_bins_and_counts_every_entry() -> None:
    episodes = _daily(25)
    k = iter(range(10**6))
    results = replay(episodes, {"r": lambda h, left, now: (next(k) % 100) / 99.0}, warmup=15)
    m = summarize(results, "r", 0.6)
    assert len(m.reliability) == 7
    assert sum(b.count for b in m.reliability) == m.n_entries
    for b in m.reliability:
        assert b.lower < b.upper
        if b.count:
            assert b.lower <= b.mean_predicted <= b.upper
            assert 0.0 <= b.observed <= 1.0
    assert 0.0 <= m.murphy_reliability <= 1.0


def test_observed_absences_come_from_transitions_not_ground_truth() -> None:
    tl = SCENARIOS["tracker_outage_14d"](2)
    observed = observed_absences(tl, ModelConfig(timezone=tl.tz))
    assert len(observed) < len([a for a in tl.absences if a.kind != "bounce"])
    ts = [t.ts for t in tl.transitions]
    gap = max(zip(ts, ts[1:], strict=False), key=lambda p: p[1] - p[0])
    assert not [e for e in observed if gap[0] < e.left_at < gap[1]]
    trips = SCENARIOS["two_short_trips"](1)
    obs = observed_absences(trips, ModelConfig(timezone=trips.tz))
    assert sum(1 for e in obs if e.duration_minutes > 36 * 60) == 2
    assert obs == sorted(obs, key=lambda e: e.left_at)


def test_baselines_run_and_v04_beats_climatology_on_the_office_worker() -> None:
    tl = SCENARIOS["office"](1)
    predictors = baseline_predictors(legacy_prior, tz=tl.tz)
    assert set(predictors) == {"homeward", "climatology", "duration", "v0.4", "preheat_knn"}
    results = replay(observed_absences(tl, ModelConfig(timezone=tl.tz)), predictors)
    scores = {name: summarize(results, name, 0.6) for name in predictors}
    for m in scores.values():
        assert 0.0 <= m.brier <= 0.25
    assert scores["v0.4"].brier < scores["duration"].brier < scores["climatology"].brier
    assert scores["preheat_knn"].brier < scores["climatology"].brier


def test_v04_predictor_matches_the_frozen_prior() -> None:
    episodes = _with_trip()
    predictors = baseline_predictors(legacy_prior, tz=DEFAULT_TZ)
    left_at = episodes[-1].left_at
    history = tuple(e for e in episodes if e.returned_at <= left_at)
    now = left_at + timedelta(hours=8)
    eps = [e for e in history if e.duration_minutes <= 36 * 60]
    trips = [e for e in history if e.duration_minutes > 36 * 60]
    local = left_at.astimezone(DEFAULT_TZ)
    expected = legacy_prior.estimate_prior(
        legacy_prior.episode_keys(eps, DEFAULT_TZ),
        legacy_prior.episode_keys(trips, DEFAULT_TZ),
        now=now,
        left_at=left_at,
        minutes_away=480.0,
        horizon_minutes=90.0,
        weekday=local.weekday(),
        is_holiday=False,
        half_life_days=28.0,
        tz=DEFAULT_TZ,
    ).probability
    assert predictors["v0.4"](history, left_at, now) == pytest.approx(expected)


def test_preheat_uses_the_nearest_days_of_the_same_class() -> None:
    episodes = _daily(25)  # every day the same: back at 17:00 + i min
    predictors = baseline_predictors(legacy_prior, tz=DEFAULT_TZ)
    left_at = episodes[-1].left_at
    history = tuple(episodes[:-1])
    knn = predictors["preheat_knn"]
    assert knn(history, left_at, left_at + timedelta(hours=8.5)) == 1.0  # 16:30, back by 18:00
    assert knn(history, left_at, left_at + timedelta(hours=2)) == 0.0  # 10:00


def _storage(tmp_path: Path) -> Path:
    def enc(e: AbsenceEpisode) -> dict:
        return {
            "left_at": e.left_at.isoformat(),
            "returned_at": e.returned_at.isoformat(),
            "weekday": e.weekday,
            "is_holiday": e.is_holiday,
        }

    eps = _with_trip()
    doc = {
        "version": 1,
        "key": "home_return_predictor.test",
        "data": {
            "schema": 1,
            "persons": {
                "person.a": {
                    "model": {
                        "episodes": [enc(e) for e in eps if e.duration_minutes <= 36 * 60],
                        "trips": [enc(e) for e in eps if e.duration_minutes > 36 * 60],
                    },
                    "mode": "auto",
                },
                "person.empty": {"model": {"episodes": [], "trips": []}},
            },
        },
    }
    path = tmp_path / "storage.json"
    path.write_text(json.dumps(doc))
    return path


def test_load_storage_v1(tmp_path: Path) -> None:
    persons = load_storage(_storage(tmp_path))
    assert set(persons) == {"person.a", "person.empty"}
    eps = persons["person.a"]
    assert len(eps) == 31 and eps == sorted(eps, key=lambda e: e.left_at)
    assert eps[0].left_at == datetime(2026, 1, 5, 7, 0, tzinfo=UTC)
    assert persons["person.empty"] == []


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate.py"), *args],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_evaluate_script_scenario_and_check(tmp_path: Path) -> None:
    out = _run("--scenario", "office", "--seeds", "1", "--check", "baseline")
    assert out.returncode == 0, out.stderr
    for name in ("climatology", "duration", "v0.4", "preheat_knn", "office", "pooled"):
        assert name in out.stdout
    bad = _run("--scenario", "no_such_scenario")
    assert bad.returncode != 0
    st = _run("--storage", str(_storage(tmp_path)), "--tz", "Europe/Rome")
    assert st.returncode == 0, st.stderr
    assert "person.a" in st.stdout
    assert "upgrade catch-up person.a" in st.stdout  # learnt / upgraded / equal


def test_evaluate_script_runs_both_checks_and_the_upgrade_rows() -> None:
    out = _run(
        "--scenario", "sparse", "--seeds", "1", "--upgrade", "--check", "baseline", "thresholds"
    )
    assert "check baseline" in out.stdout + out.stderr
    assert "== acceptance" in out.stdout  # both gates in one run
    catchup = out.stdout.split("== upgrade catch-up sparse", 1)[1]
    for name in ("homeward", "upgraded", "equal"):
        assert name in catchup


def test_predictions_do_not_change_when_the_future_is_cut_off() -> None:
    tl = SCENARIOS["two_short_trips"](1)
    observed = observed_absences(tl, ModelConfig(timezone=tl.tz))
    cut = observed[: len(observed) * 2 // 3]
    assert any(e.duration_minutes > 36 * 60 for e in cut)
    short = replay(cut, baseline_predictors(legacy_prior, tz=tl.tz))
    full = replay(observed, baseline_predictors(legacy_prior, tz=tl.tz))
    assert short and len(full) > len(short)
    for a, b in zip(short, full[: len(short)], strict=True):
        assert a.episode == b.episode and a.times == b.times
        assert a.predictions == b.predictions


def test_absences_shorter_than_one_step_are_not_counted() -> None:
    eps = _daily(16)
    blip_day = date(2026, 1, 5) + timedelta(days=16)
    blip = make_episode(
        _local(blip_day, 12 * 60, DEFAULT_TZ), _local(blip_day, 12 * 60 + 8, DEFAULT_TZ), DEFAULT_TZ
    )
    results = replay([*eps, blip], {"one": lambda h, left, now: 1.0}, warmup=15)
    assert len(results) == 2 and results[-1].times == ()
    m = summarize(results, "one", 0.6)
    assert m.n_episodes == 1 and m.hits == 1 and m.coverage == 1.0


def test_history_must_be_a_tuple() -> None:
    v04 = baseline_predictors(legacy_prior, tz=DEFAULT_TZ)["v0.4"]
    eps = _daily(3)
    now = eps[-1].left_at + timedelta(hours=1)
    with pytest.raises(TypeError):
        v04(list(eps[:-1]), eps[-1].left_at, now)


def test_preheat_slots_increase_on_the_spring_forward_day() -> None:
    knn = PreHeatKNN(tz=DEFAULT_TZ)
    for day in (date(2026, 3, 29), date(2026, 10, 25), date(2026, 1, 5)):
        slots = knn._slots(day)
        assert len(slots) == 96
        assert all(b > a for a, b in zip(slots, slots[1:], strict=False)), day
        assert slots[0] == datetime(2026, day.month, day.day, tzinfo=DEFAULT_TZ).timestamp() + 450


def test_resolve_timezone_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation, "_localtime_zone_name", lambda: None)
    assert str(resolve_timezone("Europe/Paris", environ={"TZ": "Asia/Tokyo"})) == "Europe/Paris"
    assert str(resolve_timezone(None, environ={"TZ": ":Asia/Tokyo"})) == "Asia/Tokyo"
    with pytest.raises(ValueError, match="--tz"):
        resolve_timezone(None, environ={})
    with pytest.raises(ValueError, match="unknown timezone"):
        resolve_timezone("Not/AZone", environ={})
    monkeypatch.setattr(evaluation, "_localtime_zone_name", lambda: "America/New_York")
    assert str(resolve_timezone(None, environ={})) == "America/New_York"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.01, 1.01])
def test_replay_rejects_probabilities_outside_the_unit_interval(bad: float) -> None:
    with pytest.raises(ValueError, match=r"'bad'.*2026-01-2"):
        replay(_daily(16), {"ok": lambda h, left, now: 0.5, "bad": lambda h, left, now: bad})


def test_alarm_precision() -> None:
    ep = _daily(1)[0]
    times = tuple(ep.left_at + timedelta(minutes=10 * k) for k in range(1, 5))
    res = EpisodeResult(
        ep, True, times, (False, False, True, True), {"x": (0.7, 0.1, 0.9, 0.6), "low": (0.0,) * 4}
    )
    assert summarize([res], "x", 0.6).alarm_precision == pytest.approx(2 / 3)
    assert summarize([res], "low", 0.6).alarm_precision is None
    results = replay(_daily(25), {"one": lambda h, left, now: 1.0}, warmup=15)
    m = summarize(results, "one", 0.6)
    positives = sum(sum(r.outcomes) for r in results if r.scored)
    assert m.alarm_precision == pytest.approx(positives / m.n_entries)


def test_evaluate_script_trip_hours_and_scenario_warnings(tmp_path: Path) -> None:
    st = _run("--storage", str(_storage(tmp_path)), "--tz", "Europe/Rome", "--trip-hours", "100")
    assert st.returncode == 0, st.stderr
    assert "trip_hours: 100" in st.stdout
    sc = _run("--scenario", "sparse", "--seeds", "1", "--tz", "UTC", "--trip-hours", "48")
    assert sc.returncode == 0, sc.stderr
    assert "--tz" in sc.stderr and "--trip-hours" in sc.stderr and "ignored" in sc.stderr


# ------------------------------------------------- schema-3 storage, Task 13
def _storage_v3(tmp_path: Path) -> Path:
    """A 0.5.0 store (schema 3): episode columns per person, kinds e / t / x."""
    from hrp_core.episodes import EpisodeStore
    from hrp_core.types import Episode

    eps = []
    for i, ab in enumerate(_daily(30)):
        kind = "x" if i == 3 else "e"
        eps.append(Episode(ab.left_at, ab.returned_at, kind, "w", "l"))
    trip_left = _local(date(2026, 2, 10), 9 * 60, DEFAULT_TZ)
    eps.append(Episode(trip_left, trip_left + timedelta(days=3), "t", "w", "r"))
    holiday = _local(date(2026, 2, 16), 8 * 60, DEFAULT_TZ)  # a Monday off
    eps.append(Episode(holiday, holiday + timedelta(hours=5), "e", "r", "l"))
    doc = {
        "version": 2,
        "data": {
            "schema": 3,
            "persons": {
                "person.a": {"mode": "auto", "episodes": EpisodeStore(eps).to_columns()},
                "person.empty": {"mode": "auto"},
            },
        },
    }
    path = tmp_path / "home_return_predictor.v3"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_load_storage_v3(tmp_path: Path) -> None:
    persons = load_storage(_storage_v3(tmp_path), tz=DEFAULT_TZ)
    assert set(persons) == {"person.a", "person.empty"}
    eps = persons["person.a"]
    assert len(eps) == 29 + 1 + 1  # the excluded absence is left out
    assert eps == sorted(eps, key=lambda e: e.left_at)
    assert sum(1 for e in eps if e.duration_minutes > 36 * 60) == 1
    monday = next(e for e in eps if e.left_at.date() == date(2026, 2, 16))
    assert monday.is_holiday and monday.weekday == 0
    assert persons["person.empty"] == []


def test_evaluate_script_reads_a_v3_store(tmp_path: Path) -> None:
    st = _run("--storage", str(_storage_v3(tmp_path)), "--tz", "Europe/Rome")
    assert st.returncode == 0, st.stderr
    assert "person.a" in st.stdout and "homeward" in st.stdout


# ------------------------------------------------------ acceptance checks, Task 13
def _const_results(p_by_name: dict[str, float], n: int = 4) -> list[EpisodeResult]:
    out = []
    for ep in _daily(n):
        times = tuple(ep.left_at + timedelta(minutes=10 * k) for k in range(1, 50))
        outcomes = tuple((ep.returned_at - t).total_seconds() / 60.0 <= 90 for t in times)
        preds = {name: tuple(p for _ in times) for name, p in p_by_name.items()}
        out.append(EpisodeResult(ep, True, times, outcomes, preds))
    return out


def test_acceptance_checks_a1_a2_a5() -> None:
    from hrp_core.evaluation import acceptance

    good = _const_results({"homeward": 0.2, "v0.4": 0.3})  # homeward is closer to 9/49
    bad = _const_results({"homeward": 0.5, "v0.4": 0.2})
    checks = acceptance({"good": good, "bad": bad})
    by_id = {(c.id, c.scope): c for c in checks}
    assert by_id[("A1", "good")].ok and not by_id[("A1", "bad")].ok
    a1 = by_id[("A1", "bad")]
    assert a1.limit == pytest.approx(max(1.02 * a1.reference, a1.reference + 0.002))
    assert not by_id[("A2", "pooled")].ok  # 0.5 everywhere on "bad" dominates
    assert ("A3", "return_shift") not in by_id  # no return_shift scenario given
    a5 = [c for c in checks if c.id == "A5"]
    assert a5 and all(c.scope.startswith("[") for c in a5)


def test_acceptance_a3_uses_weeks_7_to_12_after_the_change() -> None:
    from hrp_core.evaluation import a3_window
    from hrp_core.synthetic import SHIFT_DAY

    tl = SCENARIOS["return_shift"](1)
    lo, hi = a3_window(tl.tz)
    change = date(2026, 1, 5) + timedelta(days=SHIFT_DAY)  # local midnights (DST in between)
    assert lo == datetime.combine(change + timedelta(weeks=6), datetime.min.time(), tl.tz)
    assert hi == datetime.combine(change + timedelta(weeks=12), datetime.min.time(), tl.tz)


def test_replay_full_serves_f_of_h() -> None:
    from hrp_core.evaluation import replay_full

    tl = SCENARIOS["office"](1)
    steps = replay_full(tl, ModelConfig(timezone=tl.tz), until_days=20)
    away = [s for s in steps if s.prediction is not None and not s.prediction.is_home]
    assert len(away) > 500
    for s in away:
        assert s.prediction.probability == s.prediction.distribution.cdf(90.0)


# ------------------------------------------------------------- rulings round, Task 13
def test_a5_limit_follows_the_v04_gap_in_the_same_bin() -> None:
    from hrp_core.evaluation import acceptance

    same = [c for c in acceptance({"x": _const_results({"homeward": 0.5, "v0.4": 0.5})})]
    a5 = [c for c in same if c.id == "A5"]
    assert len(a5) == 1
    gap = abs(a5[0].value - a5[0].reference)  # 0.5 against 9/49
    assert a5[0].limit == pytest.approx(gap + 0.01)
    assert a5[0].ok
    alone = acceptance({"x": _const_results({"homeward": 0.5, "v0.4": 0.2})})
    a5 = [c for c in alone if c.id == "A5"]
    assert len(a5) == 1  # v0.4 has no entry in that bin: the plain 0.10
    assert a5[0].limit == pytest.approx(0.10)
    assert not a5[0].ok


def test_storage_a5_compares_the_murphy_reliability() -> None:
    from hrp_core.evaluation import storage_checks, summarize

    good = _const_results({"homeward": 0.2, "v0.4": 0.5})
    (check,) = storage_checks(good)
    assert check.id == "A5"
    assert check.value == pytest.approx(summarize(good, "homeward").murphy_reliability)
    assert check.reference == pytest.approx(summarize(good, "v0.4").murphy_reliability)
    assert check.ok
    (bad,) = storage_checks(_const_results({"homeward": 0.5, "v0.4": 0.2}))
    assert not bad.ok


def test_evaluate_script_prints_the_real_a5_and_checks_it(tmp_path: Path) -> None:
    store = str(_storage_v3(tmp_path))
    st = _run("--storage", store, "--tz", "Europe/Rome")
    assert st.returncode == 0, st.stderr
    assert "A5" in st.stdout and "murphy" in st.stdout
    st = _run("--storage", store, "--tz", "Europe/Rome", "--check", "thresholds")
    line = next(ln for ln in st.stdout.splitlines() if "murphy" in ln)
    assert st.returncode == (0 if line.endswith("ok") else 1)  # the tiny store fails it


def test_a5_ignores_a_v04_bin_with_fewer_than_100_entries() -> None:
    from hrp_core.evaluation import acceptance

    results = _const_results({"homeward": 0.5, "v0.4": 0.2})
    first = results[0]  # v0.4 has 49 entries (< 100) in homeward's bin
    results[0] = replace(first, predictions={**first.predictions, "v0.4": (0.5,) * 49})
    (a5,) = [c for c in acceptance({"x": results}) if c.id == "A5" and c.scope == "[0.43,0.57)"]
    assert a5.limit == pytest.approx(0.10)


# ------------------------------------------------------------------- upgraded stores
def _office_history(days: int = 60) -> tuple[tuple[AbsenceEpisode, ...], datetime]:
    tl = SCENARIOS["office"](1)
    eps = observed_absences(tl, ModelConfig(timezone=tl.tz))
    eps = [e for e in eps if e.left_at < eps[0].left_at + timedelta(days=days)]
    first, last = eps[0].left_at, eps[-1].returned_at
    return tuple(eps), first + (last - first) / 2


def test_upgraded_with_the_whole_past_learns_as_homeward() -> None:
    """An upgrade that warms up over every stored absence ends where live learning is."""
    history, cutoff = _office_history()
    tz = DEFAULT_TZ
    learnt = evaluation.Homeward(tz=tz).weights(history)
    warm = evaluation.Upgraded(cutoff, warmup=len(history), tz=tz)
    assert warm.weights(history, after_cutoff=True) == pytest.approx(learnt, abs=1e-12)


def test_upgraded_without_warmup_learns_only_after_the_cutoff() -> None:
    history, cutoff = _office_history()
    tz = DEFAULT_TZ
    cold = evaluation.Upgraded(cutoff, warmup=0, tz=tz)
    after = tuple(e for e in history if e.left_at >= cutoff)
    assert after and len(after) < len(history)
    k = len(cold.weights(history, after_cutoff=True))
    # before the cutoff the upgrade has not happened: equal shares, nothing learnt
    assert cold.weights(history, after_cutoff=False) == pytest.approx([1 / k] * k)
    partial = evaluation.Upgraded(cutoff, warmup=3, tz=tz)
    w_cold = cold.weights(history, after_cutoff=True)
    w_partial = partial.weights(history, after_cutoff=True)
    assert w_cold != pytest.approx(w_partial)

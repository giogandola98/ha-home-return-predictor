#!/usr/bin/env python3
"""Prequential evaluation of the return predictors against the reference baselines.

Standalone: needs no Home Assistant. Usage::

    python scripts/evaluate.py --scenario all              # synthetic scenarios, seeds 1-3
    python scripts/evaluate.py --scenario office --seeds 1 2
    python scripts/evaluate.py --storage home_return_predictor.<entry_id> --tz Europe/Rome
    python scripts/evaluate.py --scenario all --check baseline thresholds  # CI gates
    python scripts/evaluate.py --scenario all --timing     # + timing-calibration coverage

``--storage`` reads an exported ``.storage/home_return_predictor.<entry_id>`` file of
any release (schema 1 of v0.4, schema 3 from 0.5.0 on); your own data stays on your
machine. ``homeward`` is the production habit model (the expert ensemble), ``v0.4`` the
frozen prior of the last 0.4 release. See ``hrp_core/evaluation.py`` for the protocol.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import tzinfo
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# append, never insert first: its datetime.py and select.py would shadow the stdlib
sys.path.append(str(ROOT / "custom_components" / "home_return_predictor"))
sys.path.insert(0, str(ROOT / "tests" / "model"))  # the frozen v0.4 prior lives there

import legacy_prior  # noqa: E402

from hrp_core import calibration  # noqa: E402
from hrp_core.base import ModelConfig  # noqa: E402
from hrp_core.evaluation import (  # noqa: E402
    DEFAULT_HORIZON_MIN,
    DEFAULT_STEP_MIN,
    DEFAULT_THRESHOLD,
    DEFAULT_TRIP_HOURS,
    DEFAULT_WARMUP,
    Check,
    EpisodeResult,
    HouseReplay,
    Metrics,
    TimingCoverage,
    Upgraded,
    a12_literal,
    acceptance,
    baseline_predictors,
    brier_skill,
    house_checks,
    load_storage,
    observed_absences,
    replay,
    replay_house,
    resolve_timezone,
    storage_checks,
    summarize,
    timing_checks,
    timing_coverage,
    upgrade_cutoff,
)
from hrp_core.model import WARMUP_ABSENCES  # noqa: E402
from hrp_core.synthetic import SCENARIOS, couple_scenario_pair  # noqa: E402

NAMES = ("climatology", "duration", "preheat_knn", "v0.4", "homeward")


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def table(title: str, results: Sequence[EpisodeResult], threshold: float) -> dict[str, Metrics]:
    """Print one table (a row per predictor) and return the metrics."""
    metrics = {name: summarize(results, name, threshold) for name in NAMES}
    ref_d, ref_c = metrics["duration"], metrics["climatology"]
    any_m = metrics[NAMES[0]]
    print(f"\n== {title}  ({any_m.n_episodes} absences, {any_m.n_entries} predictions)")
    print(
        f"{'predictor':<12} {'brier':>7} {'BSS_dur':>8} {'BSS_clim':>8} {'brier_ep':>8} "
        f"{'logloss':>7} {'murphy':>7} {'hits':>5} {'false':>5} {'prec':>5} {'cover':>6} "
        f"{'lead':>6}"
    )
    for name, m in metrics.items():
        print(
            f"{name:<12} {_fmt(m.brier):>7} {_fmt(brier_skill(m, ref_d), 3):>8} "
            f"{_fmt(brier_skill(m, ref_c), 3):>8} {_fmt(m.brier_episode):>8} "
            f"{_fmt(m.logloss, 3):>7} {_fmt(m.murphy_reliability):>7} {m.hits:>5} "
            f"{m.false_alarms:>5} {_fmt(m.alarm_precision, 2):>5} {_fmt(m.coverage, 3):>6} "
            f"{_fmt(m.median_lead, 0):>6}"
        )
    return metrics


def reliability(m: Metrics) -> None:
    print(
        f"   reliability {m.name}: "
        + "  ".join(
            f"[{b.lower:.2f},{b.upper:.2f}) n={b.count} p={_fmt(b.mean_predicted, 2)} "
            f"o={_fmt(b.observed, 2)}"
            for b in m.reliability
        )
    )


def _replay(
    absences,
    tz: tzinfo | None,
    args: argparse.Namespace,
    trip_hours: float = DEFAULT_TRIP_HOURS,
    timing: list[TimingCoverage] | None = None,
) -> list[EpisodeResult]:
    predictors = baseline_predictors(
        legacy_prior, tz=tz, horizon_min=args.horizon, step_min=args.step, trip_hours=trip_hours
    )
    predictors["homeward"].track_pits = timing is not None
    results = replay(
        absences,
        predictors,
        warmup=args.warmup,
        step_min=args.step,
        horizon_min=args.horizon,
        trip_hours=trip_hours,
    )
    if timing is not None:  # the coverage of the homeward habits (CAL, Task 16b)
        timing.append(timing_coverage(predictors["homeward"], skip=args.warmup))
    return results


CATCHUP = ("homeward", "upgraded", "equal")


def _catchup(
    absences,
    results: Sequence[EpisodeResult],
    tz: tzinfo | None,
    args: argparse.Namespace,
    trip_hours: float = DEFAULT_TRIP_HOURS,
) -> list[EpisodeResult]:
    """The absences after an upgrade halfway through the data, three ways: learnt from
    the start (``homeward``), upgraded with the weight warm-up over the stored past
    (``upgraded``, as 0.6.0 does), upgraded at equal shares (``equal``, no warm-up)."""
    cutoff = upgrade_cutoff(absences)
    kw = {"tz": tz, "horizon_min": args.horizon, "trip_hours": trip_hours}
    upgraded = replay(
        absences,
        {
            "upgraded": Upgraded(cutoff, warmup=WARMUP_ABSENCES, **kw),
            "equal": Upgraded(cutoff, warmup=0, **kw),
        },
        warmup=args.warmup,
        step_min=args.step,
        horizon_min=args.horizon,
        trip_hours=trip_hours,
    )
    learnt = {r.episode.left_at: r.predictions["homeward"] for r in results if r.scored}
    out = []
    for r in upgraded:
        if r.scored and r.episode.left_at >= cutoff and r.episode.left_at in learnt:
            r.predictions["homeward"] = learnt[r.episode.left_at]
            out.append(r)
    return out


def catchup_table(title: str, results: Sequence[EpisodeResult], threshold: float) -> None:
    if not results:
        print(f"\n== upgrade catch-up {title}: no scored absence after the cutoff")
        return
    metrics = {name: summarize(results, name, threshold) for name in CATCHUP}
    n = metrics["homeward"].n_episodes
    print(f"\n== upgrade catch-up {title}  ({n} absences after the midpoint upgrade)")
    print(f"{'predictor':<12} {'brier':>7} {'logloss':>7} {'murphy':>7}")
    for name, m in metrics.items():
        print(
            f"{name:<12} {_fmt(m.brier):>7} {_fmt(m.logloss, 3):>7} {_fmt(m.murphy_reliability):>7}"
        )


def _scenario_job(
    job: tuple[str, int, argparse.Namespace],
) -> tuple[list[EpisodeResult], list[EpisodeResult], TimingCoverage]:
    name, seed, args = job
    calibration.ENABLED = args.calibration == "on"  # in each worker process
    tl = SCENARIOS[name](seed)
    absences = observed_absences(tl, ModelConfig(timezone=tl.tz))
    timing: list[TimingCoverage] | None = [] if _wants_timing(args) else None
    results = _replay(absences, tl.tz, args, timing=timing)
    catchup = _catchup(absences, results, tl.tz, args) if args.upgrade else []
    return results, catchup, timing[0] if timing else TimingCoverage()


def _wants_timing(args: argparse.Namespace) -> bool:
    """The PITs (a third of the replay) only for the timing table or a served map."""
    return args.timing or args.calibration == "on"


def timing_table(rows: Sequence[tuple[str, TimingCoverage]]) -> TimingCoverage:
    """Coverage of the homeward habits' q25/q50/q75, raw and calibrated (Task 16b)."""
    print("\n== timing calibration: share of arrivals before q25 / q50 / q75 (homeward)")
    print(f"{'scenario':<22} {'landmarks':>9}  {'raw':>20}  {'calibrated':>20}")
    total = TimingCoverage()
    for name, cov in rows:
        total = total + cov
        raw = " ".join(_fmt(c, 3) for c in cov.coverage(False))
        cal = " ".join(_fmt(c, 3) for c in cov.coverage(True))
        print(f"{name:<22} {cov.landmarks:>9}  {raw:>20}  {cal:>20}")
    raw = " ".join(_fmt(c, 3) for c in total.coverage(False))
    cal = " ".join(_fmt(c, 3) for c in total.coverage(True))
    print(f"{'pooled':<22} {total.landmarks:>9}  {raw:>20}  {cal:>20}")
    return total


def run_scenarios(
    args: argparse.Namespace,
) -> tuple[dict[str, list[EpisodeResult]], TimingCoverage]:
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    jobs = [(name, seed, args) for name in names for seed in args.seeds]
    if args.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            done = list(pool.map(_scenario_job, jobs))
    else:
        done = [_scenario_job(job) for job in jobs]
    per_scenario: dict[str, list[EpisodeResult]] = {}
    seeds = " ".join(str(s) for s in args.seeds)
    for name in names:
        results = [
            r for (n, _s, _a), (rs, _c, _t) in zip(jobs, done, strict=True) if n == name for r in rs
        ]
        table(f"{name} (seeds {seeds})", results, args.threshold)
        per_scenario[name] = results
    if args.upgrade:  # informational
        pooled: list[EpisodeResult] = []
        for name in names:
            rows = [
                r
                for (n, _s, _a), (_r, cs, _t) in zip(jobs, done, strict=True)
                if n == name
                for r in cs
            ]
            catchup_table(f"{name} (seeds {seeds})", rows, args.threshold)
            pooled += rows
        catchup_table("pooled", pooled, args.threshold)
    timing: dict[str, TimingCoverage] = {}
    for (name, _s, _a), (_r, _c, cov) in zip(jobs, done, strict=True):
        timing[name] = timing.get(name, TimingCoverage()) + cov
    if not _wants_timing(args):
        return per_scenario, TimingCoverage()
    return per_scenario, timing_table(list(timing.items()))


def _house_job(job: tuple[int, str]) -> HouseReplay:
    seed, mode = job
    calibration.ENABLED = mode == "on"  # in each worker process
    timelines = couple_scenario_pair(seed)
    return replay_house(timelines, ModelConfig(timezone=timelines[0].tz))


def run_house(args: argparse.Namespace) -> list[tuple[int, HouseReplay]]:
    """A12: both partners of the couple scenario replayed as one house, per seed."""
    if args.jobs > 1 and len(args.seeds) > 1:
        with ProcessPoolExecutor(min(args.jobs, len(args.seeds))) as pool:
            done = list(pool.map(_house_job, [(s, args.calibration) for s in args.seeds]))
    else:
        done = [_house_job((seed, args.calibration)) for seed in args.seeds]
    total = HouseReplay()
    print("\n== house (couple, both partners): co-arrival share and Brier of F(H)")
    print(
        f"{'seed':<6} {'rho':>6} {'true':>6} {'n':>5} {'Brier':>7} {'rho=0':>7} {'rho=1':>7}"
        f" | q25 cov: {'house':>6} {'indep':>6} {'persons':>7}"
    )
    for seed, r in zip(args.seeds, done, strict=True):
        total = total + r
        print(
            f"{seed:<6} {_fmt(r.rho, 3):>6} {_fmt(r.true_rho, 3):>6} {r.co_total:>5} "
            f"{_fmt(r.brier, 4):>7} {_fmt(r.brier_zero, 4):>7} {_fmt(r.brier_one, 4):>7}"
            f" | {_fmt(r.coverage, 3):>16} {_fmt(r.coverage_independent, 3):>6} "
            f"{_fmt(r.coverage_persons, 3):>7}"
        )
    print(
        f"pooled Brier F(H): learnt {_fmt(total.brier, 4)}, rho 0 {_fmt(total.brier_zero, 4)}, "
        f"rho 1 {_fmt(total.brier_one, 4)} ({total.brier_n} steps)"
    )
    cov, ok = a12_literal(total)
    verdict = "ok" if ok else "outside"
    print(f"A12 q25 coverage (0.25 +- 0.08): {_fmt(cov, 3)} {verdict} (informative)")
    return list(zip(args.seeds, done, strict=True))


def run_storage(args: argparse.Namespace) -> list[EpisodeResult]:
    tz = args.tzinfo
    trip_hours = DEFAULT_TRIP_HOURS if args.trip_hours is None else args.trip_hours
    print(f"timezone: {tz}, trip_hours: {trip_hours:g}")
    pooled: list[EpisodeResult] = []
    catchups: list[tuple[str, list[EpisodeResult]]] = []
    for person, absences in load_storage(args.storage, tz).items():
        results = _replay(absences, tz, args, trip_hours)
        if not any(r.scored for r in results):
            print(f"\n== {person}: {len(absences)} absences, not enough after the warm-up")
            continue
        metrics = table(person, results, args.threshold)
        if args.reliability:
            for m in metrics.values():
                reliability(m)
        pooled += results
        catchups.append((person, _catchup(absences, results, tz, args, trip_hours)))
    for person, rows in catchups:
        catchup_table(person, rows, args.threshold)
    if len(catchups) > 1:
        catchup_table("pooled", [r for _p, rows in catchups for r in rows], args.threshold)
    return pooled


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--scenario", help="'all' or a synthetic scenario name")
    src.add_argument("--storage", type=Path, help="storage export (JSON)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--tz", help="IANA timezone of the storage data (default: local)")
    parser.add_argument(
        "--trip-hours",
        type=float,
        help=f"storage: absences longer than this are trips (default {DEFAULT_TRIP_HOURS:g})",
    )
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--step", type=float, default=DEFAULT_STEP_MIN)
    parser.add_argument("--horizon", type=float, default=DEFAULT_HORIZON_MIN)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--jobs", type=int, default=0, help="worker processes (0: CPU count)")
    parser.add_argument("--reliability", action="store_true", help="print reliability tables")
    parser.add_argument(
        "--calibration",
        choices=["off", "on"],
        default="on" if calibration.ENABLED else "off",
        help="the per-person timing calibration (default: as shipped, "
        f"{'on' if calibration.ENABLED else 'off'}); 'on' to see its effect",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="scenarios: also the timing-calibration coverage table and CAL (informative "
        "while the map is off; always with --calibration on)",
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="scenarios: also the upgrade catch-up tables (always printed with --storage)",
    )
    parser.add_argument(
        "--check",
        nargs="+",
        default=[],
        choices=["baseline", "thresholds"],
        help="one or both: baseline: exit non-zero unless v0.4 beats climatology on the "
        "pooled Brier; "
        "thresholds: unless homeward meets A1, A2, A3, A5 and A12 of the spec (--scenario), "
        "or A5 on the Murphy reliability (--storage, always printed)",
    )
    args = parser.parse_args(argv)
    calibration.ENABLED = args.calibration == "on"
    if args.scenario and args.scenario != "all" and args.scenario not in SCENARIOS:
        parser.error(f"unknown scenario {args.scenario!r}; one of: all, {', '.join(SCENARIOS)}")
    if args.jobs <= 0:
        import os

        args.jobs = os.cpu_count() or 1

    started = time.monotonic()
    if args.scenario:
        ignored = [
            flag
            for flag, v in (("--tz", args.tz), ("--trip-hours", args.trip_hours))
            if v is not None
        ]
        if ignored:
            print(
                f"warning: {', '.join(ignored)} ignored with --scenario "
                "(scenarios carry their own timezone and the default trip threshold)",
                file=sys.stderr,
            )
    if args.storage:
        try:
            args.tzinfo = resolve_timezone(args.tz)
        except ValueError as err:
            parser.error(str(err))
    per_scenario, timing = run_scenarios(args) if args.scenario else ({}, TimingCoverage())
    pooled = [r for rs in per_scenario.values() for r in rs] if args.scenario else []
    if args.storage:
        pooled = run_storage(args)
    if not any(r.scored for r in pooled):
        print("no scored absences", file=sys.stderr)
        return 1
    metrics = table("pooled", pooled, args.threshold)
    if args.reliability:
        for m in metrics.values():
            reliability(m)
    print(f"\n({time.monotonic() - started:.1f} s)")
    code = 0
    if "baseline" in args.check:
        v04, clim = metrics["v0.4"].brier, metrics["climatology"].brier
        if not v04 < clim:
            print(f"CHECK FAILED: v0.4 Brier {v04:.4f} >= climatology {clim:.4f}", file=sys.stderr)
            code = 1
        else:
            print(f"check baseline: OK (v0.4 Brier {v04:.4f} < climatology {clim:.4f})")
    if args.storage:  # A5 on real data is always shown
        a5 = report_thresholds(storage_checks(pooled))
        return max(code, a5 if "thresholds" in args.check else 0)
    if "thresholds" in args.check:
        checks = acceptance(per_scenario)
        if calibration.ENABLED:  # the coverage gate binds only what is served
            checks += timing_checks(timing)
        elif args.timing:
            print("\n== CAL (informative: the timing calibration is not served)")
            for c in timing_checks(timing):
                verdict = "ok" if c.ok else "worse"
                print(
                    f"{c.id:<4} {c.scope:<22} {c.value:>8.4f} {c.reference:>8.4f} "
                    f"{c.limit:>8.4f}  {verdict} (informative)"
                )
        if args.scenario in ("all", "couple"):
            checks += house_checks(run_house(args))
        code = max(code, report_thresholds(checks))
    return code


def report_thresholds(checks: Sequence[Check]) -> int:
    """Print the acceptance table; 1 when a criterion fails."""
    print("\n== acceptance (homeward vs v0.4; A5 bins: predicted vs observed)")
    print(f"{'id':<4} {'scope':<22} {'value':>8} {'ref':>8} {'limit':>8}  result")
    for c in checks:
        print(
            f"{c.id:<4} {c.scope:<22} {c.value:>8.4f} {c.reference:>8.4f} {c.limit:>8.4f}  "
            + ("ok" if c.ok else "FAIL")
        )
    failed = [c for c in checks if not c.ok]
    if failed:
        names = ", ".join(f"{c.id} {c.scope}" for c in failed)
        print(f"CHECK FAILED: {names}", file=sys.stderr)
        return 1
    print(f"check thresholds: OK ({len(checks)} criteria)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

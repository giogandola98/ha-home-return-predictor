#!/usr/bin/env python3
"""Prequential evaluation of the return predictors against the reference baselines.

Standalone: needs no Home Assistant. Usage::

    python scripts/evaluate.py --scenario all              # synthetic scenarios, seeds 1-3
    python scripts/evaluate.py --scenario office --seeds 1 2
    python scripts/evaluate.py --storage home_return_predictor.<entry_id> --tz Europe/Rome
    python scripts/evaluate.py --scenario all --check baseline   # CI gate

``--storage`` reads an exported ``.storage/home_return_predictor.<entry_id>`` file
(your own data stays on your machine). See ``hrp_core/evaluation.py`` for the protocol.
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
sys.path.insert(0, str(ROOT / "custom_components" / "home_return_predictor"))
sys.path.insert(0, str(ROOT / "tests" / "model"))  # the frozen v0.4 prior lives there

import legacy_prior  # noqa: E402

from hrp_core.base import ModelConfig  # noqa: E402
from hrp_core.evaluation import (  # noqa: E402
    DEFAULT_HORIZON_MIN,
    DEFAULT_STEP_MIN,
    DEFAULT_THRESHOLD,
    DEFAULT_TRIP_HOURS,
    DEFAULT_WARMUP,
    EpisodeResult,
    Metrics,
    baseline_predictors,
    brier_skill,
    load_storage,
    observed_absences,
    replay,
    resolve_timezone,
    summarize,
)
from hrp_core.synthetic import SCENARIOS  # noqa: E402

NAMES = ("climatology", "duration", "preheat_knn", "v0.4")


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
    absences, tz: tzinfo | None, args: argparse.Namespace, trip_hours: float = DEFAULT_TRIP_HOURS
) -> list[EpisodeResult]:
    predictors = baseline_predictors(
        legacy_prior, tz=tz, horizon_min=args.horizon, step_min=args.step, trip_hours=trip_hours
    )
    return replay(
        absences,
        predictors,
        warmup=args.warmup,
        step_min=args.step,
        horizon_min=args.horizon,
        trip_hours=trip_hours,
    )


def _scenario_job(job: tuple[str, int, argparse.Namespace]) -> list[EpisodeResult]:
    name, seed, args = job
    tl = SCENARIOS[name](seed)
    return _replay(observed_absences(tl, ModelConfig(timezone=tl.tz)), tl.tz, args)


def run_scenarios(args: argparse.Namespace) -> list[EpisodeResult]:
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    jobs = [(name, seed, args) for name in names for seed in args.seeds]
    if args.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            done = list(pool.map(_scenario_job, jobs))
    else:
        done = [_scenario_job(job) for job in jobs]
    pooled: list[EpisodeResult] = []
    for name in names:
        results = [r for (n, _s, _a), rs in zip(jobs, done, strict=True) if n == name for r in rs]
        seeds = " ".join(str(s) for s in args.seeds)
        table(f"{name} (seeds {seeds})", results, args.threshold)
        pooled += results
    return pooled


def run_storage(args: argparse.Namespace) -> list[EpisodeResult]:
    tz = args.tzinfo
    trip_hours = DEFAULT_TRIP_HOURS if args.trip_hours is None else args.trip_hours
    print(f"timezone: {tz}, trip_hours: {trip_hours:g}")
    pooled: list[EpisodeResult] = []
    for person, absences in load_storage(args.storage).items():
        results = _replay(absences, tz, args, trip_hours)
        if not any(r.scored for r in results):
            print(f"\n== {person}: {len(absences)} absences, not enough after the warm-up")
            continue
        metrics = table(person, results, args.threshold)
        if args.reliability:
            for m in metrics.values():
                reliability(m)
        pooled += results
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
        "--check",
        choices=["baseline"],
        help="exit non-zero unless v0.4 beats climatology on the pooled Brier",
    )
    args = parser.parse_args(argv)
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
    pooled = run_scenarios(args) if args.scenario else run_storage(args)
    if not any(r.scored for r in pooled):
        print("no scored absences", file=sys.stderr)
        return 1
    metrics = table("pooled", pooled, args.threshold)
    if args.reliability:
        for m in metrics.values():
            reliability(m)
    print(f"\n({time.monotonic() - started:.1f} s)")
    if args.check == "baseline":
        v04, clim = metrics["v0.4"].brier, metrics["climatology"].brier
        if not v04 < clim:
            print(f"CHECK FAILED: v0.4 Brier {v04:.4f} >= climatology {clim:.4f}", file=sys.stderr)
            return 1
        print(f"check baseline: OK (v0.4 Brier {v04:.4f} < climatology {clim:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

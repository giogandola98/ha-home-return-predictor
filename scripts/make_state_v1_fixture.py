#!/usr/bin/env python3
"""Regenerate ``tests/model/fixtures/state_v1.json`` (a schema-1 store file).

The fixture is what a v0.4 install writes to ``.storage``: the v0.4 model
(``KernelBayesReturnModel``) driven over a synthetic scenario, wrapped in the
Home Assistant ``Store`` envelope (major version 1). Synthetic person ids only.

- ``person.a``: office worker with two trips, a full 3000-entry prediction log,
  and an absence in progress at the end (``is_home`` false).
- ``person.b``: a short rotating-shift history, at home; not configured in the
  integration test (persons no longer configured must be migrated too).

The generator needs the v0.4 model (its prediction log was removed in 0.5.0), so it
runs from a checkout of the last 0.4 release; the fixture itself is frozen::

    git worktree add /tmp/hrp-0.4.1 v0.4.1
    cp scripts/make_state_v1_fixture.py /tmp/hrp-0.4.1/scripts/
    (cd /tmp/hrp-0.4.1 && python scripts/make_state_v1_fixture.py)
    cp /tmp/hrp-0.4.1/tests/model/fixtures/state_v1.json tests/model/fixtures/
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, time, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# append, never insert first: its datetime.py and select.py would shadow the stdlib
sys.path.append(str(ROOT / "custom_components" / "home_return_predictor"))

from hrp_core import ModelConfig, PresenceTransition  # noqa: E402

try:  # v0.4 only (see the module docstring)
    from hrp_core import KernelBayesReturnModel  # type: ignore[attr-defined]  # noqa: E402
    from hrp_core.maturity import MAX_RESOLVED  # type: ignore[attr-defined]  # noqa: E402
except ImportError:
    raise SystemExit("run this script from a v0.4.1 checkout (see its docstring)") from None
from hrp_core.synthetic import (  # noqa: E402
    DEFAULT_START,
    DEFAULT_TZ,
    fixed_schedule_person,
    replay_online,
    rotating_shift_person,
    trip,
)

OUT = ROOT / "tests" / "model" / "fixtures" / "state_v1.json"
ENTRY_ID = "fixture_entry"
STORE_KEY = f"home_return_predictor.{ENTRY_ID}"


def _person_a() -> dict:
    config = ModelConfig(timezone=DEFAULT_TZ)
    timeline = fixed_schedule_person(days=110, seed=3)
    for day, seed in ((30, 21), (75, 22)):
        start = datetime.combine(DEFAULT_START + timedelta(days=day), time(10), DEFAULT_TZ)
        timeline = trip(timeline, start, seed=seed, days=3.0, km=300.0)
    current = timeline.absences[-1]
    model = KernelBayesReturnModel(config)
    until = current.left_at
    for _ in replay_online(model, timeline, step_minutes=5.0, until=until):
        pass
    # The last absence is in progress when the store was written.
    model.observe_transition(PresenceTransition(current.left_at, False))
    data = model.to_dict()
    resolved = len(data["log"]["resolved"]["ts"])
    if resolved != MAX_RESOLVED:
        raise SystemExit(f"expected a full log of {MAX_RESOLVED} entries, got {resolved}")
    if len(data["trips"]) != 2:
        raise SystemExit(f"expected two trips, got {len(data['trips'])}")
    return {
        "model": data,
        "mode": "auto",
        "is_home": False,
        "left_at": current.left_at.isoformat(),
        "event_left_at": None,
        "bootstrapped": True,
    }


def _person_b() -> dict:
    model = KernelBayesReturnModel(ModelConfig(timezone=DEFAULT_TZ))
    timeline = rotating_shift_person(days=14, seed=4)
    for _ in replay_online(model, timeline, step_minutes=30.0):
        pass
    last = timeline.absences[-1]
    return {
        "model": model.to_dict(),
        "mode": "live",
        "is_home": True,
        "left_at": None,
        "event_left_at": last.left_at.isoformat(),
        "bootstrapped": True,
    }


def main() -> None:
    document = {
        "version": 1,
        "minor_version": 1,
        "key": STORE_KEY,
        "data": {"schema": 1, "persons": {"person.a": _person_a(), "person.b": _person_b()}},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

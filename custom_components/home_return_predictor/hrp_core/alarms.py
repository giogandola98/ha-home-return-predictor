"""The single alarm rule (spec section 4.7), shared by ``scoring``, ``maturity`` and ``evaluation``.

A leaf module: it imports nothing from the rest of the core.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_STEP_MIN = 10


@dataclass(frozen=True, slots=True)
class AlarmResult:
    hit: bool
    false_alarms: int
    lead_min: float | None
    alarm_entries: int = 0  # landmarks with the signal on
    true_alarm_entries: int = 0  # ... of which the return was within the horizon


def alarm_runs(
    probs: Sequence[float],
    outcomes: Sequence[int],
    threshold: float,
    off_hysteresis: float = 0.05,
    *,
    minutes_to_return: Sequence[float] | None = None,
    step_min: float = DEFAULT_STEP_MIN,
) -> AlarmResult:
    """The single alarm rule (also used by ``evaluation``).

    A run starts at the first landmark with ``p >= threshold`` and stays on while
    ``p >= threshold - off_hysteresis``. A run containing a landmark whose outcome is 1
    is a *hit* (the first such run sets ``lead_min``: minutes from its first "on"
    landmark to the arrival); a run without one is a *false alarm*.

    ``minutes_to_return`` gives the minutes from each landmark to the arrival; when
    omitted the landmarks are taken to be ``step_min`` apart, the last one a step
    before the arrival. That default lead is approximate (the real last landmark is
    up to one step before the arrival): pass ``minutes_to_return`` for exact leads.
    """
    if len(probs) != len(outcomes):
        raise ValueError("probs and outcomes differ in length")
    n = len(probs)
    if minutes_to_return is None:
        minutes_to_return = [(n - i) * float(step_min) for i in range(n)]
    elif len(minutes_to_return) != n:
        raise ValueError("minutes_to_return and probs differ in length")
    off = threshold - off_hysteresis
    hit, false_alarms, lead = False, 0, None
    entries = true_entries = 0
    start: int | None = None
    positive = False

    def close() -> None:
        nonlocal hit, false_alarms, lead
        if not positive:
            false_alarms += 1
        elif not hit:
            hit, lead = True, minutes_to_return[start]  # type: ignore[index]

    for i, (p, y) in enumerate(zip(probs, outcomes, strict=True)):
        on = p >= threshold if start is None else p >= off
        if on:
            if start is None:
                start, positive = i, False
            positive = positive or bool(y)
            entries += 1
            true_entries += bool(y)
        elif start is not None:
            close()
            start = None
    if start is not None:
        close()
    return AlarmResult(hit, false_alarms, lead, entries, true_entries)

"""Candidates of the house while an announced return is in force (Phase 5 review M1).

The announced entry stays, and the live persons' own candidates join it, sorted by
ETA: a partner coming back early with GPS still pre-heats. Learning persons stay out
("act only in live mode"), and so does a live person on a trip predicted from habits
only, the very prediction the announcement overrides.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from custom_components.home_return_predictor.coordinator import (
    ANNOUNCED_CANDIDATE,
    HRPCoordinator,
    PersonResult,
)
from custom_components.home_return_predictor.hrp_core.base import Prediction
from custom_components.home_return_predictor.hrp_core.maturity import MaturityReport
from custom_components.home_return_predictor.hrp_core.survival import (
    GRID,
    ArrivalDistribution,
)

NOW = datetime(2026, 3, 2, 12, 0, tzinfo=UTC)
ANNOUNCED = NOW + timedelta(days=3)
MATURITY = MaturityReport(1.0, 1.0, 20, 0, 20, 60, 30.0, 0.5)


def _person(
    pid: str, mode: str, *, gps: bool, on_trip: bool = False, at: float = 40.0
) -> PersonResult:
    dist = ArrivalDistribution(
        tuple(0.0 if x < at else 1.0 for x in GRID), kinematic_mass=0.8 if gps else 0.0
    )
    prediction = Prediction(
        probability=1.0,
        prior_probability=None,
        likelihood_ratio=1.0,
        eta=NOW + timedelta(minutes=at),
        eta_habit=None,
        eta_position=None,
        approach_speed_kmh=None,
        approach_class=None,
        distance_m=None,
        is_home=False,
        reason={"on_trip": on_trip},
        distribution=dist,
    )
    return PersonResult(
        entity_id=pid,
        slug=pid.split(".")[1],
        name=pid,
        is_home=False,
        prediction=prediction,
        maturity=MATURITY,
        mode="auto",
        effective_mode=mode,
        returning=True,
        reason="",
        arrival=dist,
        arrival_now=NOW,
    )


def _candidates(*persons: PersonResult) -> list:
    house = HRPCoordinator._aggregate(
        {p.entity_id: p for p in persons}, now=NOW, announced=ANNOUNCED
    )
    assert house.announced == ANNOUNCED
    return [(pid, eta) for pid, _, eta in house.candidates]


def test_a_live_gps_approaching_person_keeps_their_candidate() -> None:
    assert _candidates(_person("person.a", "live", gps=True, on_trip=True)) == [
        ("person.a", NOW + timedelta(minutes=40)),
        (ANNOUNCED_CANDIDATE, ANNOUNCED),
    ]


def test_a_learning_person_has_no_candidate_while_announced() -> None:
    assert _candidates(
        _person("person.a", "learning", gps=True),
        _person("person.b", "live", gps=False, at=90.0),
    ) == [("person.b", NOW + timedelta(minutes=90)), (ANNOUNCED_CANDIDATE, ANNOUNCED)]


def test_a_live_habit_only_person_on_trip_has_no_candidate_while_announced() -> None:
    assert _candidates(_person("person.a", "live", gps=False, on_trip=True)) == [
        (ANNOUNCED_CANDIDATE, ANNOUNCED)
    ]
